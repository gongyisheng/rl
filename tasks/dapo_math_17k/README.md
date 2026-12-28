# DAPO Math 17K

Train with GRPO and score centering for 250 steps. Evaluate on the original AIME 2024 questions with 16 responses per problem.

## Setup

Follow the setup for [eight H200s](../README.md#h200-setup) or [one RTX PRO 6000](../README.md#rtx-pro-6000-setup), then run from the repository root inside the container.

```bash
hf download --repo-type dataset zhuzilin/dapo-math-17k dapo-math-17k.jsonl --local-dir /root/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024
wandb login
```

**Run one script at a time.** Startup stops Ray, SGLang and Python processes. H200 scripts skip cleanup on SkyPilot or when `RAY_API_SERVER_ADDRESS` is set.

## Eight H200s

Use two training GPUs and six rollout GPUs for LoRA, or four of each for full training. Both modes enable rollout routing replay (`--use-rollout-routing-replay`). AIME runs at startup and every 25 steps. Run only the setup commands for your model.

### Qwen3.6-35B-A3B with DFlash2

Use SGLang with DFlash2 and sampling masks. The FP8 target serves up to 96 requests per GPU.

```bash
hf download Qwen/Qwen3.6-35B-A3B --local-dir /root/models/Qwen3.6-35B-A3B
hf download Qwen/Qwen3.6-35B-A3B-FP8 --local-dir /root/models/Qwen3.6-35B-A3B-FP8
hf download incoai/Qwen3.6-35B-A3B-DFlash2 --local-dir /root/models/Qwen3.6-35B-A3B-DFlash2
```

- **LoRA** `bash tasks/dapo_math_17k/8xh200/qwen36_35b_a3b_grpo_dapo_math_17k_lora.sh`
- **Full** `bash tasks/dapo_math_17k/8xh200/qwen36_35b_a3b_grpo_dapo_math_17k.sh`

### Qwen3.5-35B-A3B-Base

Prepare FP8 routed experts once for 256 requests per rollout GPU.

```bash
hf download Qwen/Qwen3.5-35B-A3B-Base --local-dir /root/models/Qwen3.5-35B-A3B-Base
OMP_NUM_THREADS=4 python3 tasks/dapo_math_17k/8xh200/prepare_fp8_ckpt.py --source /root/models/Qwen3.5-35B-A3B-Base
```

- **LoRA** `bash tasks/dapo_math_17k/8xh200/qwen35_35b_a3b_base_grpo_dapo_math_17k_lora.sh`
- **Full** `bash tasks/dapo_math_17k/8xh200/qwen35_35b_a3b_base_grpo_dapo_math_17k.sh`

### Qwen3-30B-A3B-Base

Prepare FP8 routed experts once for 192 requests per rollout GPU.

```bash
hf download Qwen/Qwen3-30B-A3B-Base --local-dir /root/models/Qwen3-30B-A3B-Base
OMP_NUM_THREADS=4 python3 tasks/dapo_math_17k/8xh200/prepare_fp8_ckpt.py
```

- **LoRA** `bash tasks/dapo_math_17k/8xh200/qwen3_30b_a3b_base_grpo_dapo_math_17k_lora.sh`
- **Full** `bash tasks/dapo_math_17k/8xh200/qwen3_30b_a3b_base_grpo_dapo_math_17k.sh`

## One RTX PRO 6000

Training and rollouts share the GPU. Qwen2.5 evaluates every five steps and Qwen3 every ten. Full Qwen3 training needs local NVMe space under `/data/offload/`.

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
