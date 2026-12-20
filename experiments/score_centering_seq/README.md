# Sequence score centering

Train Qwen3-4B-Base with LoRA on [DAPO Math 17K](../../tasks/dapo_math_17k/README.md) and compare AIME 2024 accuracy across two runs.

1. GRPO + token score centering + MIS
2. GSPO + sequence score centering + sequence MIS

Both variants use [Miles `feat/seqsc`](https://github.com/gongyisheng/miles/tree/feat/seqsc) with `train.py --colocate`. All eight H200s alternate between rollout and training at TP=1. Each rollout collects 32 accepted prompts × 8 responses for one optimizer step. SGLang keeps a copy of the frozen FP8 base in host memory so Miles only sends updated LoRA weights before the next rollout.

Each GPU runs one SGLang engine with FP8 W8A8, an FP8 KV cache, and 64-token KV pages. The static memory fraction is `0.75` to leave room for the trainer. `ROLLOUT_REQUESTS_PER_ENGINE` sets the per-engine Miles client limit, SGLang request limit, and maximum decode CUDA graph batch size together. It defaults to 512. The sampling mask holds up to 128 candidates to accommodate ties at top-k 20.

An earlier SGLang benchmark on one H200 per engine measured a throughput increase from 14,107 to 16,090 output tokens/s (+14%) for 3,072 DAPO requests with output lengths from 256 to 768 tokens. The comparison used a saved rank-32 adapter, sampling support log probabilities, and four pauses with retraction to simulate weight updates. Larger batches of 768 and 1,024 requests decoded faster without pauses but took longer to finish this workload. The benchmark did not measure colocated training throughput.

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
hf download Qwen/Qwen3-4B-Base --local-dir /root/models/Qwen3-4B-Base
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024
```

## SGLang patch

SGLang `6840aa640` casts Qwen3 attention and MLP inputs to FP8 without a scale. This fails in `apply_fp8_linear` during CUDA graph capture. [sglang.patch](sglang.patch) lets the FP8 linear layers quantize activations and compute their scales together. It also retries the startup `/freeze_gc` request for up to two seconds when Miles skips server warmup and the HTTP listener is still starting.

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
bash experiments/score_centering_seq/dapo_math_17k/qwen3_4b_base_gspo_dapo_math_17k_lora_rollout_fp8_w8a8_is_seq_mis.sh \
    --wandb-mode offline --debug-exit-after-rollout 1 --skip-eval-before-train \
    --rollout-batch-size 2 --global-batch-size 16 --rollout-max-response-len 2048 \
    --save-interval 1 --eval-interval 1 --n-samples-per-eval-prompt 1 --eval-max-response-len 2048
```
