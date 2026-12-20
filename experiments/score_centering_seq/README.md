# Sequence score centering

Train [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) or [Qwen3-30B-A3B-Base](https://huggingface.co/Qwen/Qwen3-30B-A3B-Base) with LoRA on [DAPO Math 17K](../../tasks/dapo_math_17k/README.md) and compare AIME 2024 accuracy across two runs per model.

1. GRPO + token score centering + MIS
2. GSPO + sequence score centering + sequence MIS

Each run uses [Miles `feat/seqsc`](https://github.com/gongyisheng/miles/tree/feat/seqsc) with `train_async.py --fully-async` for 250 optimizer steps. Two H200s train at TP=1 while six generate rollouts. Each step uses 32 accepted prompts × 8 responses. Training responses are capped at 8,192 tokens. Evaluation uses the 32,768-token context including the prompt. SGLang `6840aa640` reserves two positions, leaving up to 32,766 tokens for prompt and response combined.

## SGLang rollout settings

By default, each rollout GPU runs one SGLang engine at TP=1 and EP=1. Both models use FP8 W8A8 rollouts, FA3, an FP8 KV cache and 64-token KV pages. The sampling mask holds up to 128 candidates for ties at top-k 20. The 4B runs use a static memory fraction of `0.85`.

`ROLLOUT_REQUESTS_PER_ENGINE` defaults to 512 and sets the Miles client limit, SGLang request limit and maximum decode CUDA graph batch size per engine. `ROLLOUT_CONCURRENCY` defaults to the engine count times this limit, or 3,072 samples across six engines. `ASYNC_DATA_BUFFER_CAPACITY_FACTOR` and `MAX_WEIGHT_STALENESS` both default to 4 for 4B and 8 for 30B. Miles retracts in-flight generation and flushes the KV cache before broadcasting updated adapter weights after each optimizer step.

### 30B LoRA and rollout tuning

For the 30B model, Miles expands `--target-modules all-linear` to attention Q/K/V/O and every expert's gate, up, and down projections. Each of the 48 layers has 128 experts with separate rank-32 adapters. The router selects eight experts per token. The router itself, embeddings, and LM head stay frozen.

`ROLLOUT_EP` defaults to 1 and `ROLLOUT_TP` defaults to `ROLLOUT_EP`. Set `ROLLOUT_EP=2` to run three two-GPU engines at TP=2 and EP=2. `TRAINER_EP` independently controls training and defaults to 2.

SGLang pairs the `triton_v2` LoRA backend with the `lora_triton` MoE runner. `ROLLOUT_MEM_FRACTION_STATIC` defaults to `0.90`.

In a 70-second SGLang test, 512 requests per engine delivered about 14,030 output tokens/s per H200, up from 11,285 at 320. The test used continuous DAPO requests, the 8,192-token training cap, sampling support log-probabilities and a synthetic rank-32 adapter. It counted partial responses at cutoff and excluded training and weight updates.

- Keep the decode graph limit equal to the request limit. At 320 active requests, a graph limit of 256 forced eager decoding. At that same load, Triton beat CuTeDSL by about 19% and prefill chunks of 4,096, 8,192 and 16,384 tokens performed within 1% on DAPO. Both scripts use 8,192.
- Radix caching stays disabled. At 320 requests per engine, enabling it improved throughput by 1.7–2.7% with eight responses per prompt on the same engine, and by 0.1–1.1% in trials with a mid-run pause and cache flush.
- If weight updates need more memory or Miles drops stale groups, try `ROLLOUT_REQUESTS_PER_ENGINE=256 ROLLOUT_MEM_FRACTION_STATIC=0.85`. This reached about 10,100 tokens/s per H200.
- A single H200 held 2,028,544 KV tokens at the default memory fraction. If many evaluations approach 32K and SGLang reports KV pressure, `ROLLOUT_REQUESTS_PER_ENGINE=56` fits 56 full contexts per single-GPU engine. This also lowers training concurrency.

## Setup

Set up the Miles fork in the dedicated container.

```bash
fork=https://github.com/gongyisheng/miles.git
if [[ -d /root/miles/.git ]]; then
    git -C /root/miles fetch "$fork" feat/seqsc &&
        git -C /root/miles switch --detach FETCH_HEAD
else
    git clone --depth 1 --branch feat/seqsc "$fork" /root/miles
fi
```

Download the datasets and the model you plan to run.

```bash
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024

# 4B
hf download Qwen/Qwen3-4B-Base --local-dir /root/models/Qwen3-4B-Base

# 30B
hf download Qwen/Qwen3-30B-A3B-Base --local-dir /root/models/Qwen3-30B-A3B-Base
```

Training uses the original BF16 checkpoint. SGLang quantizes the 4B model on load. **For 30B only**, convert the Base checkpoint once on a free GPU to produce the 128×128 FP8 weight blocks required by the SGLang MoE runner.

```bash
nvidia-smi
python3 /root/miles/tools/convert_hf_to_fp8.py \
    --model-dir /root/models/Qwen3-30B-A3B-Base \
    --save-dir /root/models/Qwen3-30B-A3B-Base-FP8 \
    --strategy block --block-size 128 128
```

## SGLang patch

On SGLang `6840aa640`, [sglang.patch](sglang.patch) retries the startup `/freeze_gc` request for up to two seconds when Miles skips server warmup and the HTTP listener is still starting. The patch also fixes FP8 input scaling for the dense 4B model.

From the RL repository root, check and apply the patch once per fresh SGLang checkout, before launching training. Set `sglang_root` to the checkout used by the training environment.

```bash
sglang_root=/sgl-workspace/sglang
patch_file="$PWD/experiments/score_centering_seq/sglang.patch"
git -C "$sglang_root" apply --check "$patch_file" &&
    git -C "$sglang_root" apply "$patch_file"
```

To verify that the patch is already applied, run `git -C "$sglang_root" apply --reverse --check "$patch_file"`. To undo it after training, run `git -C "$sglang_root" apply --reverse "$patch_file"`.

## Launch

On SkyPilot, each variant reuses the training cluster at `http://127.0.0.1:8265` or [starts it](start_ray.sh) and waits for Ray Jobs to respond. SkyPilot's management cluster stays running. On a dedicated host, each script stops Ray, SGLang, and Python processes before starting Ray. Setting `RAY_API_SERVER_ADDRESS` explicitly skips both cleanup and startup on any host and submits directly to that Ray Jobs URL.

Choose one launcher from the repository root. Each runs GRPO followed by GSPO. Arguments apply only to GRPO, so you can resume it before starting a fresh GSPO run.

```bash
bash experiments/score_centering_seq/dapo_math_17k/run_4b.sh
bash experiments/score_centering_seq/dapo_math_17k/run_30b.sh
```

For a short 30B check, launch one variant directly. This runs one optimizer step on 16 responses, saves the adapter, and evaluates one response per AIME problem. The 2,048-token caps keep the check short and can truncate answers.

```bash
ROLLOUT_CONCURRENCY=96 bash experiments/score_centering_seq/dapo_math_17k/qwen3_30b_a3b_base_gspo_dapo_math_17k_lora_rollout_fp8_w8a8_is_seq_mis.sh \
    --wandb-mode offline --debug-exit-after-rollout 1 --skip-eval-before-train \
    --rollout-batch-size 2 --global-batch-size 16 --rollout-max-response-len 2048 \
    --save-interval 1 --eval-interval 1 --n-samples-per-eval-prompt 1 --eval-max-response-len 2048
```
