# Token, prompt and rollout mean loss on DAPO Math 17K

Compare AIME 2024 accuracy after training Qwen3-30B-A3B-Base on DAPO Math 17K with GRPO and rank-32 LoRA. Token mean weights every unmasked token equally. Prompt mean averages loss over all unmasked tokens across a prompt’s eight responses, then weights each nonempty prompt equally. Rollout mean averages loss over the unmasked tokens in each response, then weights each response equally.

## Setup

Use a dedicated eight-H200 container. Two GPUs train LoRA on the BF16 Base checkpoint and six run one SGLang rollout engine each. Only the routed expert weights are quantized to FP8. SGLang also uses an FP8 KV cache. Use the [Miles fork on `feat/prompt-mean-loss`](https://github.com/gongyisheng/miles/tree/feat/prompt-mean-loss) at `/root/miles` and an [SGLang build with sampling mask support](https://github.com/sgl-project/sglang/tree/6840aa640ded75028bd81ac2d4415d98593981e3).

```bash
fork=https://github.com/gongyisheng/miles.git
branch=feat/prompt-mean-loss
if [[ ! -d /root/miles/.git ]]; then
    git clone --depth 1 --branch "$branch" "$fork" /root/miles
elif git -C /root/miles show-ref --verify --quiet "refs/heads/$branch"; then
    git -C /root/miles switch "$branch" && git -C /root/miles pull --ff-only "$fork" "$branch"
else
    git -C /root/miles fetch "$fork" "$branch" && git -C /root/miles switch -c "$branch" FETCH_HEAD
fi

hf download --repo-type dataset zhuzilin/dapo-math-17k dapo-math-17k.jsonl --local-dir /root/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024
hf download Qwen/Qwen3-30B-A3B-Base --local-dir /root/models/Qwen3-30B-A3B-Base
wandb login
```

From the RL repository root, prepare AIME with DAPO’s boxed-answer instructions for DeepScaler grading. Run the CPU converter once to create `/root/models/Qwen3-30B-A3B-Base-FP8-Experts` alongside the original checkpoint. Allow 31 GiB of additional disk space. The converter uses 128×128 blocks with FP32 scales and leaves the router, attention layers and other weights unchanged.

```bash
python3 experiments/prompt_mean/dapo_math_17k/prepare_aime.py
OMP_NUM_THREADS=4 python3 experiments/prompt_mean/prepare_fp8_ckpt.py
```

Apply the [Megatron Bridge patch](megatron_bridge.patch) once per fresh training environment. It lets BF16 grouped LoRA reuse expert inputs when they need no padding. The commands below target the installed Bridge package (`0.7.0+a0c6d6e0` on the H200 cluster).

```bash
bridge_root=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("megatron.bridge").origin).resolve().parents[2])')
patch_file="$PWD/experiments/prompt_mean/megatron_bridge.patch"
if ! git -C "$bridge_root" apply -p2 --reverse --check "$patch_file" 2>/dev/null; then
    git -C "$bridge_root" apply -p2 --check "$patch_file" &&
        git -C "$bridge_root" apply -p2 "$patch_file"
fi
```

## Run

All three variants use the checkpoint’s default chat template for DAPO training and AIME evaluation. It ends at the assistant header and leaves the model free to generate its own reasoning. Generation stops at the Base model’s EOS token `<|endoftext|>` (151643), the chat turn boundary `<|im_end|>` (151645), or the length limit.

Each engine allows 64 concurrent requests by default, for 384 across the six engines. Set `ROLLOUT_REQUESTS_PER_ENGINE` to change the per-engine limit and the derived total.

The two trainer GPUs split the experts. Miles uses `max_tokens_per_gpu` to pack training microbatches with a budget of 24,576 tokens per GPU, including prompts. The separate `response_length` setting caps training responses at 8,192 tokens. Evaluation uses the full 32,768-token context, including the prompt. Each optimizer step uses 32 prompts with eight responses each. The trainer sends updated LoRA weights to the rollout engines every five optimizer steps.

From the RL repository root, run token mean, prompt mean and rollout mean in that order for 250 steps each (750 total). Extra arguments apply only to token mean. Outside SkyPilot, the scripts stop Ray, SGLang and Python processes unless `RAY_API_SERVER_ADDRESS` is set.

```bash
bash experiments/prompt_mean/dapo_math_17k/run.sh
```
