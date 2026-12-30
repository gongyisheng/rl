# Reverse Text on eight H200s

Train Qwen3-30B-A3B-Base with asynchronous GRPO and score centering, updating all parameters or using rank-32 LoRA. The model reverses the word order of lowercase, punctuation-free sentences of 8–16 words from the [Reverse Text dataset](https://huggingface.co/datasets/gongyisheng/reverse-text). Training reward and evaluation accuracy use exact match after removing complete `<think>…</think>` blocks, a final Qwen stop token and surrounding whitespace.

## Setup

Follow the [eight-H200 setup](../README.md#h200-setup), then run from the repository root inside the container. Full training uses four GPUs for BF16 training and four for FP8 rollouts. LoRA uses two for training and six for rollouts.

```bash
hf download --repo-type dataset gongyisheng/reverse-text train.jsonl eval.jsonl --local-dir /root/datasets/reverse-text
hf download Qwen/Qwen3-30B-A3B-Base --local-dir /root/models/Qwen3-30B-A3B-Base
# Skip this conversion if the FP8 experts are already prepared for DAPO Math 17K.
OMP_NUM_THREADS=4 python3 tasks/dapo_math_17k/8xh200/prepare_fp8_ckpt.py
wandb login
```

## Run

Choose one script on a dedicated node. Startup stops Ray, SGLang and Python processes unless running on SkyPilot or using `RAY_API_SERVER_ADDRESS`. Make sure all eight GPUs are free when cleanup is skipped.

**Full-parameter training**

```bash
bash tasks/reverse_text/8xh200/qwen3_30b_a3b_base_grpo_reverse_text.sh
```

**LoRA**

```bash
bash tasks/reverse_text/8xh200/qwen3_30b_a3b_base_grpo_reverse_text_lora.sh
```

Both runs train for 250 steps with 32 prompts and eight responses per prompt. Miles samples one response for each of the 128 held-out prompts at startup and every 25 steps. For both splits, Miles applies Qwen’s chat template to each three-shot prompt as one user message. Generation ends when the model emits a Qwen stop token or reaches 128 generated tokens.

Each rollout GPU allows up to 512 requests by default, for 2,048 total with full training or 3,072 with LoRA. Set `ROLLOUT_REQUESTS_PER_ENGINE` to adjust the per-GPU limit or `ROLLOUT_CONCURRENCY` to override the total. Extra arguments go to Miles. Both scripts save rollout data under `/data/rollouts/reverse_text/` and skip checkpoints.
