#!/bin/bash
# WARNING: haven't been well tuned
export FLASHINFER_DISABLE_VERSION_CHECK=1
export GPUS_PER_NODE=8
# will prevent ray from buffering stdout/stderr
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

# Never stop SkyPilot's management services or an explicitly selected cluster.
if [[ -z "${SKYPILOT_RAY_NODE_IP:-}" && -z "${RAY_API_SERVER_ADDRESS:-}" ]]; then
   pkill sglang
   ray stop --force
   sleep 5 # Wait for processes to terminate gracefully
   # Force kill any remaining processes.
   # Note: `pkill -9 python` is broad and can be risky.
   pkill -9 sglang
   pkill -9 ray
   pkill -9 python
fi

set -ex

num_steps=250
learning_rate=1e-6
response_length=16384
max_tokens_per_gpu=24576
context_length=32768
actor_num_gpus=4
rollout_num_gpus=$((GPUS_PER_NODE - actor_num_gpus))
rollout_num_gpus_per_engine=2
rollout_num_engines=$((rollout_num_gpus / rollout_num_gpus_per_engine))
rollout_requests_per_engine=${ROLLOUT_REQUESTS_PER_ENGINE:-96}
rollout_mem_fraction_static=${ROLLOUT_MEM_FRACTION_STATIC:-0.90}
sampling_support_limit=128
ROLLOUT_CONCURRENCY=${ROLLOUT_CONCURRENCY:-$((rollout_num_engines * rollout_requests_per_engine))}
ASYNC_DATA_BUFFER_CAPACITY_FACTOR=${ASYNC_DATA_BUFFER_CAPACITY_FACTOR:-8}
MAX_WEIGHT_STALENESS=${MAX_WEIGHT_STALENESS:-8}

run_name="qwen4_35b_a3b_grpo_intellect_3_rl_math"
rollout_run_dir="/data/rollouts/intellect_3_rl_math/${run_name}/$(date -u +%Y%m%dT%H%M%S%N)"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
MILES_ROOT=/root/miles
trainer_checkpoint=/root/models/Qwen4-35B-A3B
rollout_checkpoint=/root/models/Qwen4-35B-A3B-FP8
draft_model_path=/root/models/Qwen4-35B-A3B-DFlash2
MODEL_ARGS_LINE="$(python3 "${MILES_ROOT}/miles/utils/external_utils/model_args_utils.py" "qwen4-35B-A3B")" || exit 1
read -ra MODEL_ARGS <<< "${MODEL_ARGS_LINE}"

CKPT_ARGS=(
   # Miles uses the rollout checkpoint's FP8 metadata for each full weight update.
   --hf-checkpoint "${rollout_checkpoint}"
   --ref-load "${trainer_checkpoint}"
   --custom-model-provider-path tasks.intellect_3_rl_math.model_provider.get_qwen4_model_provider
   --megatron-to-hf-mode raw
   # Allow FP8 rounding on the first sync and skip the vision tower and frozen PLE table.
   --check-weight-update-equal
   --check-weight-update-allow-quant-error
   --check-weight-update-skip-list visual. ple_embedding.
)

ASYNC_ARGS=(
   --fully-async
   --async-max-concurrent-samples "${ROLLOUT_CONCURRENCY}"
   --async-data-buffer-capacity-factor "${ASYNC_DATA_BUFFER_CAPACITY_FACTOR}"
   --rollout-submission-granularity sample
   --max-weight-staleness "${MAX_WEIGHT_STALENESS}"
   --async-unused-samples-handler drop
   --update-weights-interval 1
   --pause-generation-mode retract
   --update-weight-transfer-mode broadcast
   --update-weight-buffer-size 268435456
)

ROLLOUT_ARGS=(
   --use-distributed-post
   --save-debug-rollout-data "${rollout_run_dir}/rollout_{rollout_id}.pt"
   --prompt-data /root/datasets/intellect-3-rl-math/intellect-3-rl-math.jsonl
   --input-key prompt
   --label-key label
   --apply-chat-template
   --apply-chat-template-kwargs '{"enable_thinking":true}'
   --rollout-shuffle
   --balance-data
   --rollout-seed 42
   --rm-type deepscaler
   --custom-rm-path tasks.common.rewards.deepscaler
   --reward-key reward
   --num-rollout "${num_steps}"
   --rollout-batch-size 32
   --n-samples-per-prompt 8
   --rollout-max-response-len "${response_length}"
   # The context limit includes both prompt and response during rollout and eval.
   --max-seq-len "${context_length}"
   --rollout-temperature 1
   --rollout-top-p 0.95
   --rollout-top-k 20
   --rollout-top-logprobs-num "${sampling_support_limit}"
   --dynamic-sampling-filter-path miles.rollout.filter_hub.common_filters.apply_reward_nonzero_std_filter

   --global-batch-size 256
)

EVAL_ARGS=(
   --eval-reward-key accuracy
   --eval-interval 25
   --eval-prompt-data aime-2026 /root/datasets/aime-2026/aime-2026.jsonl
   --eval-input-key prompt
   --eval-label-key label
   --n-samples-per-eval-prompt 16
   --eval-max-response-len "${context_length}"
   --eval-temperature 1
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 4
   --expert-tensor-parallel-size 1
   --linear-attention-backend flashqla

   --seq-length "${context_length}"
   --max-position-embeddings "${context_length}"
   --qkv-format thd
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${max_tokens_per_gpu}"
   --log-probs-chunk-size 2048
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 4
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --loss-type score_centering
   --score-centering-is mis
   --score-centering-mis-low 0.5
   --score-centering-mis-high 5.0
   --use-rollout-logprobs
   --use-rollout-routing-replay
   --disable-grpo-std-normalization
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --observe-training-entropy
   --entropy-coef 0.00
)

OPTIMIZER_ARGS=(
   --optimizer adam
   # Keep the full model's Adam state in host memory.
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
   --lr "${learning_rate}"
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

WANDB_ARGS=(
   --use-wandb
   --wandb-host https://wandb.ai/
   --wandb-project rl-intellect-3-rl-math
   --wandb-team osmosis-staging
   --wandb-group "${run_name}"
   --disable-wandb-random-suffix
)

SGLANG_ARGS=(
   --sglang-dtype bfloat16
   --sglang-quantization fp8
   # DFlash2 verifies eight tokens per block. Score centering requires both thresholds at 1.
   --sglang-speculative-algorithm DFLASH
   --sglang-speculative-draft-model-path "${draft_model_path}"
   --sglang-speculative-draft-model-quantization unquant
   --sglang-speculative-draft-kv-cache-dtype bf16
   --sglang-speculative-num-draft-tokens 8
   --sglang-speculative-use-block-verification
   --sglang-speculative-accept-threshold-single 1.0
   --sglang-speculative-accept-threshold-acc 1.0
   --sglang-load-format auto
   --sglang-kv-cache-dtype fp8_e4m3
   --rollout-num-gpus-per-engine "${rollout_num_gpus_per_engine}"
   --sglang-ep-size "${rollout_num_gpus_per_engine}"
   --sglang-context-length "${context_length}"
   --sglang-json-model-override-args '{"language_model_only": true}'
   --sglang-ple-offload-embedding
   --sglang-linear-attn-prefill-backend flashinfer
   --sglang-moe-runner-backend triton
   --sglang-attention-backend fa3
   --sglang-page-size 64
   --sglang-sampling-mask-max-tokens "${sampling_support_limit}"
   --sglang-enable-fp32-lm-head
   --sglang-mem-fraction-static "${rollout_mem_fraction_static}"
   --sglang-disable-radix-cache
   --sglang-max-mamba-cache-size "${rollout_requests_per_engine}"
   --sglang-server-concurrency "${rollout_requests_per_engine}"
   --sglang-max-running-requests "${rollout_requests_per_engine}"
   --sglang-cuda-graph-max-bs-decode "${rollout_requests_per_engine}"
   --sglang-chunked-prefill-size 4096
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

if [[ -z "${RAY_API_SERVER_ADDRESS:-}" ]]; then
   bash "${REPO_ROOT}/experiments/score_centering_seq/start_ray.sh"
fi

ray job submit --address="${RAY_API_SERVER_ADDRESS:-http://127.0.0.1:8265}" \
   --working-dir "${REPO_ROOT}" \
   --runtime-env-json='{
     "env_vars": {
        "PYTHONPATH": "/root/miles:/root/Megatron-LM",
        "WANDB_CONSOLE": "off",
        "WANDB_X_DISABLE_STATS": "true",
        "OMP_NUM_THREADS": "4",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "NCCL_ALGO": "Ring",
        "SGLANG_HEALTH_CHECK_TIMEOUT": "120",
        "NVTE_FLASH_ATTN_V2": "0",
        "NVTE_FLASH_ATTN_V3": "1",
        "NVTE_FLASH_ATTN_V4": "0"
     }
   }' \
   -- python3 "${MILES_ROOT}/train_async.py" \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node "${actor_num_gpus}" \
   --num-gpus-per-node "${GPUS_PER_NODE}" \
   --rollout-num-gpus "${rollout_num_gpus}" \
   --calculate-per-token-loss \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${EVAL_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "${ASYNC_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "$@"
