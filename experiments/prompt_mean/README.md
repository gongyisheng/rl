# Token, prompt and rollout mean loss on DAPO Math 17K

Compare AIME 2024 accuracy after training Qwen3.6-35B-A3B on DAPO Math 17K with GRPO and rank-32 LoRA. Token mean weights every unmasked token equally. Prompt mean averages loss over all unmasked tokens across a prompt’s eight responses, then weights each nonempty prompt equally. Rollout mean averages loss over the unmasked tokens in each response, then weights each response equally.

## Setup

Use a dedicated eight-H200 container. Two GPUs train in BF16 and six run one SGLang engine each. Each engine uses Qwen’s FP8 target and the [DFlash2 draft](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2) in BF16. Use the [Miles fork](https://github.com/gongyisheng/miles/tree/feat/prompt-mean-loss) at `/root/miles` and an SGLang build with DFlash2 and sampling mask support. The cluster uses [SGLang `6840aa6`](https://github.com/sgl-project/sglang/tree/6840aa640ded75028bd81ac2d4415d98593981e3).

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
hf download Qwen/Qwen3.6-35B-A3B --local-dir /root/models/Qwen3.6-35B-A3B
hf download Qwen/Qwen3.6-35B-A3B-FP8 --local-dir /root/models/Qwen3.6-35B-A3B-FP8
hf download incoai/Qwen3.6-35B-A3B-DFlash2 --local-dir /root/models/Qwen3.6-35B-A3B-DFlash2
wandb login
```

From the RL repository root, prepare a copy of AIME with DAPO’s boxed-answer instructions so DeepScaler can grade the final answers. Apply the [Megatron Bridge patch](megatron_bridge.patch) once per fresh training environment. It lets BF16 grouped LoRA reuse expert inputs when they need no padding. The commands below target the installed Bridge package (`0.7.0+a0c6d6e0` on the H200 cluster).

```bash
python3 experiments/prompt_mean/dapo_math_17k/prepare_aime.py

bridge_root=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("megatron.bridge").origin).resolve().parents[2])')
patch_file="$PWD/experiments/prompt_mean/megatron_bridge.patch"
if ! git -C "$bridge_root" apply -p2 --reverse --check "$patch_file" 2>/dev/null; then
    git -C "$bridge_root" apply -p2 --check "$patch_file" &&
        git -C "$bridge_root" apply -p2 "$patch_file"
fi
```

## Run

All three variants use the Qwen3.6 chat template for DAPO training and AIME evaluation. Thinking is enabled by default. SGLang uses the `DFLASH` algorithm with the DFlash2 checkpoint and an eight-token verification block. The target model supplies the sampling probabilities for score centering. Each engine allows 64 concurrent requests by default, for 384 across the six engines. Set `ROLLOUT_REQUESTS_PER_ENGINE` to change the per-engine limit and the derived total.

The two trainer GPUs split the experts. Miles uses `max_tokens_per_gpu` to pack training microbatches with a budget of 24,576 tokens per GPU, including prompts. The separate `response_length` setting caps training responses at 20,480 tokens. Evaluation uses the full 32,768-token context, including the prompt. Each optimizer step uses 32 prompts with eight responses each. The trainer sends updated LoRA weights to the rollout engines every five optimizer steps.

From the RL repository root, run token mean, prompt mean and rollout mean in that order for 100 steps each. Extra arguments apply only to token mean. Outside SkyPilot, the scripts stop Ray, SGLang and Python processes unless `RAY_API_SERVER_ADDRESS` is set.

```bash
bash experiments/prompt_mean/dapo_math_17k/run.sh
```
