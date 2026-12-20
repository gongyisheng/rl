#!/bin/bash
export FLASHINFER_DISABLE_VERSION_CHECK=1
export GPUS_PER_NODE=1
# will prevent ray from buffering stdout/stderr
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# for rerun the task
pkill sglang
ray stop --force
sleep 5 # Wait for processes to terminate gracefully
# Force kill any remaining processes.
# Note: `pkill -9 python` is broad and can be risky.
pkill -9 sglang
pkill -9 ray
pkill -9 python

set -ex

version="v1"
alpha="1e-3"
run_name="qwen3_4b_base_dapo_dapo_math_17k_${version}_lora_alpha_${alpha}"
rollout_run_dir="/data/rollouts/length_control/${run_name}/$(date -u +%Y%m%dT%H%M%S%N)"

ckpt_base_dir="/data/length_control/dapo_math_17k/${run_name}"
ckpt_run_dir="${ckpt_base_dir}/$(date -u +%Y%m%dT%H%M%S%N)"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
MILES_ROOT=/root/miles
CONFIG_PATH="${SCRIPT_DIR}/../reward_alpha_${alpha}.yaml"
MODEL_ARGS_LINE="$(python3 "${MILES_ROOT}/miles/utils/external_utils/model_args_utils.py" "qwen3-4B")" || exit 1
read -ra MODEL_ARGS <<< "${MODEL_ARGS_LINE}"

CKPT_ARGS=(
   --hf-checkpoint /root/models/Qwen3-4B-Base/
   # --ref-load /root/models/Qwen3-4B-Base/
   --megatron-to-hf-mode bridge
   --save "${ckpt_run_dir}"
   --save-interval 10
)

LORA_ARGS=(
   --lora-rank 32                    # LoRA rank (typical values: 8, 16, 32, 64)
   --lora-alpha 32                   # LoRA alpha (usually 2x rank)
   --lora-dropout 0.0                # LoRA dropout (0.0 for RL training)
   --target-modules "all-linear"
   --megatron-to-hf-mode bridge
)

ROLLOUT_ARGS=(
   --save-debug-rollout-data "${rollout_run_dir}/rollout_{rollout_id}.pt"
   --prompt-data /root/datasets/dapo-math-17k/dapo-math-17k.jsonl
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --balance-data
   --rollout-seed 42
   --rm-type deepscaler
   --custom-rm-path "experiments.length_control.rewards.${version}"
   --group-rm
   --num-rollout 250
   --rollout-batch-size 32
   --n-samples-per-prompt 8
   --rollout-max-response-len 16384
   # Qwen3-4B-Base's context window includes both prompt and response (also used by eval).
   --rollout-max-context-len 32768
   --rollout-temperature 1
   --over-sampling-batch-size 32
   --dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std
   --custom-config-path "${CONFIG_PATH}"

   --global-batch-size 256
)

EVAL_ARGS=(
   --eval-function-path experiments.length_control.evaluation.MathEvalRolloutFn
   --eval-interval 10
   --eval-prompt-data aime-2024 /root/datasets/aime-2024/aime-2024.jsonl
   --n-samples-per-eval-prompt 16
   --eval-max-response-len 32768
   --eval-temperature 1
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --qkv-format thd
   --use-dynamic-batch-size
   --max-tokens-per-gpu 8192
   --log-probs-max-tokens-per-gpu 8192
   # Bound vocabulary-sized temporary tensors for long responses.
   --log-probs-chunk-size 512
   # Activation checkpointing for long responses.
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
)

GRPO_ARGS=(
   --advantage-estimator grpo
   # --use-kl-loss # enable with --ref-load
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --observe-training-entropy
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
   --disable-grpo-std-normalization
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-5 # Higher LR often works better for LoRA
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

WANDB_ARGS=(
   --use-wandb
   --wandb-host https://wandb.ai/
   --wandb-project rl-length-control-dapo-math-17k
   --wandb-group "${run_name}"
   --disable-wandb-random-suffix
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.75
   --sglang-max-running-requests 32
   --sglang-cuda-graph-max-bs-decode 256
   --sglang-chunked-prefill-size 2048
)

MISC_ARGS=(
   --seed 42
   # default dropout in megatron is 0.1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)


# launch the master node of ray in container
ray start --head --node-ip-address 127.0.0.1 --num-gpus $GPUS_PER_NODE --disable-usage-stats

ray job submit --address="http://127.0.0.1:8265" \
   --working-dir "${REPO_ROOT}" \
   --runtime-env-json='{
     "env_vars": {
        "PYTHONPATH": "/root/Megatron-LM",
        "WANDB_CONSOLE": "off",
        "WANDB_X_DISABLE_STATS": "true",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "NCCL_ALGO": "Ring",
        "SGLANG_TIMEOUT_KEEP_ALIVE": "60",
        "NVTE_FLASH_ATTN_V2": "1",
        "NVTE_FLASH_ATTN_V3": "0",
        "NVTE_FLASH_ATTN_V4": "0"
     }
   }' \
   -- python3 /root/miles/train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node $GPUS_PER_NODE \
   --colocate \
   --calculate-per-token-loss \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${LORA_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${EVAL_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "$@"
