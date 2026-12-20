# Sequence score centering

Train [Qwen3-30B-A3B-Base](https://huggingface.co/Qwen/Qwen3-30B-A3B-Base) with LoRA on [DAPO Math 17K](../../tasks/dapo_math_17k/README.md) and compare AIME 2024 accuracy across two runs.

1. GRPO + token score centering + MIS
2. GSPO + sequence score centering + sequence MIS

Both variants use [Miles `feat/seqsc`](https://github.com/gongyisheng/miles/tree/feat/seqsc) with `train_async.py --fully-async`. Two H200s train at TP=1 and EP=2. The other six H200s run three SGLang engines with TP=2 and EP=2 per engine. Each optimizer step uses 32 accepted prompts × 8 responses.

`TRAINER_EP` and `ROLLOUT_EP` independently set the trainer and SGLang expert parallelism. Both default to 2. Changing either leaves GPU allocation, engine count, and request limits unchanged.

SGLang pairs the `triton_v2` LoRA backend with the `lora_triton` MoE runner for FP8 W8A8 rollouts. It uses an FP8 KV cache, 64-token KV pages, and a static memory fraction of `0.85`. The sampling mask holds up to 128 candidates for ties at top-k 20.

`ROLLOUT_REQUESTS_PER_ENGINE` sets the Miles client limit, SGLang request limit, and maximum decode CUDA graph batch size per engine. It defaults to 512. `ROLLOUT_CONCURRENCY` defaults to 1,536 total in-flight samples across the three engines. `ASYNC_DATA_BUFFER_CAPACITY_FACTOR` and `MAX_WEIGHT_STALENESS` both default to 8. Miles retracts in-flight generation for each weight update and broadcasts updated adapter weights after every optimizer step.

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

Download the model and datasets.

```bash
hf download Qwen/Qwen3-30B-A3B-Base --local-dir /root/models/Qwen3-30B-A3B-Base
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024
```

Training uses the original BF16 checkpoint. The SGLang MoE runner requires 128×128 FP8 weight blocks. Convert the same Base checkpoint once on a free GPU before launching either variant.

```bash
nvidia-smi
python3 /root/miles/tools/convert_hf_to_fp8.py \
    --model-dir /root/models/Qwen3-30B-A3B-Base \
    --save-dir /root/models/Qwen3-30B-A3B-Base-FP8 \
    --strategy block --block-size 128 128
```

## SGLang patch

On SGLang `6840aa640`, [sglang.patch](sglang.patch) retries the startup `/freeze_gc` request for up to two seconds when Miles skips server warmup and the HTTP listener is still starting. The patch also fixes FP8 input scaling for dense Qwen3 layers, which this MoE model bypasses.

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

Run both variants sequentially from the repository root. Arguments to `run.sh` apply only to the GRPO run, so you can resume it before starting a fresh GSPO run.

```bash
bash experiments/score_centering_seq/dapo_math_17k/run.sh
```

For a short check, launch one variant directly. This runs one optimizer step on 16 responses, saves the adapter, and evaluates one response per AIME problem. The 2,048-token caps keep the check short and can truncate answers.

```bash
ROLLOUT_CONCURRENCY=96 bash experiments/score_centering_seq/dapo_math_17k/qwen3_30b_a3b_base_gspo_dapo_math_17k_lora_rollout_fp8_w8a8_is_seq_mis.sh \
    --wandb-mode offline --debug-exit-after-rollout 1 --skip-eval-before-train \
    --rollout-batch-size 2 --global-batch-size 16 --rollout-max-response-len 2048 \
    --save-interval 1 --eval-interval 1 --n-samples-per-eval-prompt 1 --eval-max-response-len 2048
```
