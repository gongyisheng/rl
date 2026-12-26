# DAPO Math 17K

Train with GRPO, score centering and masked importance sampling (0.5–5.0). Answer-only responses earn zero training reward. AIME 2024 evaluation measures correctness with 16 responses per problem.

## Setup

Follow the setup for [eight H200s](../README.md#h200-setup) or [one RTX PRO 6000](../README.md#rtx-pro-6000-setup), then run from the repository root inside the container.

```bash
hf download --repo-type dataset zhuzilin/dapo-math-17k dapo-math-17k.jsonl --local-dir /root/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024
wandb login
```

**Run one training command at a time.** Startup stops Ray and kills SGLang and Python processes. The H200 scripts skip cleanup on SkyPilot or when `RAY_API_SERVER_ADDRESS` is set. All scripts forward extra arguments and save debug rollouts without model checkpoints.

## Eight H200s

Runs take 100 steps with AIME evaluation every 10 steps. LoRA uses two training GPUs and six rollout GPUs. Full training uses four of each and offloads Adam state to host memory. Prepare the boxed-answer AIME prompts once.

```bash
python3 experiments/prompt_mean/dapo_math_17k/prepare_aime.py
```

### Qwen3.6-35B-A3B with DFlash2

Both modes train in BF16 with an 8,192-token response cap. SGLang verifies eight-token blocks from the BF16 DFlash2 draft against the FP8 target. Use a build with DFlash2 and sampling mask support.

```bash
hf download Qwen/Qwen3.6-35B-A3B --local-dir /root/models/Qwen3.6-35B-A3B
hf download Qwen/Qwen3.6-35B-A3B-FP8 --local-dir /root/models/Qwen3.6-35B-A3B-FP8
hf download incoai/Qwen3.6-35B-A3B-DFlash2 --local-dir /root/models/Qwen3.6-35B-A3B-DFlash2
```

- **LoRA** `bash tasks/dapo_math_17k/8xh200/qwen36_35b_a3b_grpo_dapo_math_17k_lora.sh`
- **Full** `bash tasks/dapo_math_17k/8xh200/qwen36_35b_a3b_grpo_dapo_math_17k.sh`

### Qwen3.5-35B-A3B-Base

Training and rollouts use BF16 with an 8,192-token training response cap.

```bash
hf download Qwen/Qwen3.5-35B-A3B-Base --local-dir /root/models/Qwen3.5-35B-A3B-Base
```

- **LoRA** `bash tasks/dapo_math_17k/8xh200/qwen35_35b_a3b_base_grpo_dapo_math_17k_lora.sh`
- **Full** `bash tasks/dapo_math_17k/8xh200/qwen35_35b_a3b_base_grpo_dapo_math_17k.sh`

### Qwen3-30B-A3B-Base

Train rank-32 LoRA on the BF16 checkpoint with token-mean GRPO and an 8,192-token training response cap. SGLang uses FP8 routed experts and an FP8 KV cache. The trainer sends updated adapters every five steps.

Download the Base checkpoint and run the CPU converter once. Skip conversion if `/root/models/Qwen3-30B-A3B-Base-FP8-Experts` already exists. The converted checkpoint needs about 30 GiB of additional disk space.

```bash
hf download Qwen/Qwen3-30B-A3B-Base --local-dir /root/models/Qwen3-30B-A3B-Base
OMP_NUM_THREADS=4 python3 experiments/prompt_mean/prepare_fp8_ckpt.py
```

- **LoRA** `bash tasks/dapo_math_17k/8xh200/qwen3_30b_a3b_base_grpo_dapo_math_17k_lora.sh`

## One RTX PRO 6000

Training and rollouts share the GPU for 250 steps. Qwen2.5 evaluates every five steps and Qwen3 every ten. Full Qwen3 training needs local NVMe space under `/data/offload/`.

### Qwen2.5-3B

```bash
hf download Qwen/Qwen2.5-3B --local-dir /root/models/Qwen2.5-3B
```

- **LoRA** `bash tasks/dapo_math_17k/1xpro_6000/qwen25_3b_dapo_dapo_math_17k_lora.sh`
- **Full** `bash tasks/dapo_math_17k/1xpro_6000/qwen25_3b_dapo_dapo_math_17k.sh`

### Qwen3-4B-Base

```bash
hf download Qwen/Qwen3-4B-Base --local-dir /root/models/Qwen3-4B-Base
```

- **LoRA** `bash tasks/dapo_math_17k/1xpro_6000/qwen3_4b_base_dapo_dapo_math_17k_lora.sh`
- **Full** `bash tasks/dapo_math_17k/1xpro_6000/qwen3_4b_base_dapo_dapo_math_17k.sh`
