# INTELLECT-3 RL Math on eight H200s

Train Qwen4-35B-A3B on [INTELLECT-3 RL Math](https://huggingface.co/datasets/gongyisheng/intellect-3-rl-math) with asynchronous GRPO and score centering. Compare [AIME 2026](https://huggingface.co/datasets/gongyisheng/aime-2026) accuracy for full training and rank-32 LoRA.

## Setup

Use one node with eight H200s. Full training uses four GPUs for BF16 training and four for FP8 rollouts. LoRA uses two GPUs for BF16 training and six single-GPU FP8 engines (TP=1) for rollouts and evaluation.

Follow the [H200 setup](../README.md#h200-setup) for [Miles `main`](https://github.com/radixark/miles/tree/main). Install FlashQLA and use [`sglang-miles`](https://github.com/sgl-project/sglang/tree/sglang-miles) with DFlash2 and Qwen4 LoRA support. Run these commands inside the container.

```bash
hf download --repo-type dataset gongyisheng/intellect-3-rl-math intellect-3-rl-math.jsonl --local-dir /root/datasets/intellect-3-rl-math
hf download --repo-type dataset gongyisheng/aime-2026 aime-2026.jsonl --local-dir /root/datasets/aime-2026
hf download Qwen/Qwen4-35B-A3B --local-dir /root/models/Qwen4-35B-A3B
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /root/models/Qwen4-35B-A3B-FP8
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /root/models/Qwen4-35B-A3B-DFlash2
wandb login
```

## Run

From the repository root, choose one script. **Startup stops Ray, SGLang and Python processes** unless you use SkyPilot or set `RAY_API_SERVER_ADDRESS`.

**Full training**

```bash
bash tasks/intellect_3_rl_math/8xh200/qwen4_35b_a3b_grpo_intellect_3_rl_math.sh
```

**LoRA**

```bash
bash tasks/intellect_3_rl_math/8xh200/qwen4_35b_a3b_grpo_intellect_3_rl_math_lora.sh
```

LoRA defaults to 160 concurrent requests per engine (`ROLLOUT_REQUESTS_PER_ENGINE`) and a static memory fraction of 0.9 (`ROLLOUT_MEM_FRACTION_STATIC`).

Each run takes 250 steps with 32 prompts and eight responses per prompt. Miles evaluates AIME 2026 at startup and every 25 steps with 16 responses per problem.

Both scripts forward extra arguments to Miles and save rollouts under `/data/rollouts/intellect_3_rl_math/` without training checkpoints.
