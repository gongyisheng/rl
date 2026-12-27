# INTELLECT-3 RL Math on eight H200s

Train Qwen3-30B-A3B-Base or Qwen4-35B-A3B on [INTELLECT-3 RL Math](https://huggingface.co/datasets/gongyisheng/intellect-3-rl-math) with asynchronous GRPO and score centering. Compare full training and rank-32 LoRA using [AIME 2024](https://huggingface.co/datasets/zhuzilin/aime-2024) accuracy for Qwen3 and [AIME 2026](https://huggingface.co/datasets/gongyisheng/aime-2026) accuracy for Qwen4.

## Setup

Use one node with eight H200s. Full training uses four GPUs for BF16 training and four for FP8 rollouts. LoRA uses two GPUs for BF16 training and six single-GPU FP8 engines (TP=1) for rollouts and evaluation.

Follow the [H200 setup](../README.md#h200-setup) for [Miles `main`](https://github.com/radixark/miles/tree/main). Run the shared commands and the setup for your model from the repository root inside the container.

```bash
hf download --repo-type dataset gongyisheng/intellect-3-rl-math intellect-3-rl-math.jsonl --local-dir /root/datasets/intellect-3-rl-math
wandb login
```

### Qwen3-30B-A3B-Base

Both training modes reuse the AIME 2024 prompts and FP8 routed experts from DAPO Math 17K. Prepare each once.

```bash
hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024
python3 experiments/prompt_mean/dapo_math_17k/prepare_aime.py
hf download Qwen/Qwen3-30B-A3B-Base --local-dir /root/models/Qwen3-30B-A3B-Base
OMP_NUM_THREADS=4 python3 tasks/dapo_math_17k/8xh200/prepare_fp8_ckpt.py
```

### Qwen4-35B-A3B

Install FlashQLA and use [`sglang-miles`](https://github.com/sgl-project/sglang/tree/sglang-miles) with DFlash2 and Qwen4 LoRA support.

```bash
hf download --repo-type dataset gongyisheng/aime-2026 aime-2026.jsonl --local-dir /root/datasets/aime-2026
hf download Qwen/Qwen4-35B-A3B --local-dir /root/models/Qwen4-35B-A3B
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /root/models/Qwen4-35B-A3B-FP8
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /root/models/Qwen4-35B-A3B-DFlash2
```

## Run

From the repository root, choose one script. **Startup stops Ray, SGLang and Python processes** unless you use SkyPilot or set `RAY_API_SERVER_ADDRESS`.

Each run takes 250 steps with 32 prompts and eight responses per prompt. Miles evaluates AIME at startup and every 25 steps with 16 responses per problem. All scripts forward extra arguments to Miles and save rollouts under `/data/rollouts/intellect_3_rl_math/` without training checkpoints.

### Qwen3-30B-A3B-Base

Both modes allow up to 8,192 response tokens during training and default to 192 concurrent requests per rollout GPU.

**Full training**

```bash
bash tasks/intellect_3_rl_math/8xh200/qwen3_30b_a3b_base_grpo_intellect_3_rl_math.sh
```

**LoRA**

```bash
bash tasks/intellect_3_rl_math/8xh200/qwen3_30b_a3b_base_grpo_intellect_3_rl_math_lora.sh
```

### Qwen4-35B-A3B

**Full training**

```bash
bash tasks/intellect_3_rl_math/8xh200/qwen4_35b_a3b_grpo_intellect_3_rl_math.sh
```

**LoRA**

```bash
bash tasks/intellect_3_rl_math/8xh200/qwen4_35b_a3b_grpo_intellect_3_rl_math_lora.sh
```

LoRA defaults to 160 concurrent requests per engine (`ROLLOUT_REQUESTS_PER_ENGINE`) and a static memory fraction of 0.9 (`ROLLOUT_MEM_FRACTION_STATIC`).
