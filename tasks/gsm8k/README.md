# GSM8K

Train Qwen2.5-3B with GRPO, score centering and masked importance sampling (0.5–5.0). Training and rollouts share one RTX PRO 6000 for 250 steps. Miles evaluates GSM8K test accuracy every five steps.

## Setup

Complete the [RTX PRO 6000 setup](../README.md#rtx-pro-6000-setup), then run from the repository root inside the container.

```bash
hf download --repo-type dataset zhuzilin/gsm8k --local-dir /root/datasets/gsm8k
hf download Qwen/Qwen2.5-3B --local-dir /root/models/Qwen2.5-3B
wandb login
```

## Run

Choose one command on a dedicated host. Startup stops Ray and kills SGLang and Python processes. Both runs save debug rollouts without model checkpoints.

- **LoRA** `bash tasks/gsm8k/1xpro_6000/qwen25_3b_dapo_gsm8k_lora.sh`
- **Full** `bash tasks/gsm8k/1xpro_6000/qwen25_3b_dapo_gsm8k.sh`
