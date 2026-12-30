# Countdown-4 on eight H200s

Train Qwen3-30B-A3B-Base with asynchronous GRPO and score centering on [Countdown-4](https://huggingface.co/datasets/gongyisheng/countdown-4). Accuracy measures how often a single expression reaches the target using all four numbers exactly once and keeping all intermediate values positive integers.

## Setup

Follow the [H200 setup](../README.md#h200-setup) for [Miles `main`](https://github.com/radixark/miles/tree/main). Full training uses four GPUs for BF16 training and four for FP8 rollouts. Rank-32 LoRA uses two for training and six for rollouts.

Run from the repository root inside the container. Prepare the FP8 experts only once per checkpoint.

```bash
hf download --repo-type dataset gongyisheng/countdown-4 train.jsonl eval.jsonl --local-dir /root/datasets/countdown-4
hf download Qwen/Qwen3-30B-A3B-Base --local-dir /root/models/Qwen3-30B-A3B-Base
if [[ ! -d /root/models/Qwen3-30B-A3B-Base-FP8-Experts ]]; then
    OMP_NUM_THREADS=4 python3 tasks/dapo_math_17k/8xh200/prepare_fp8_ckpt.py
fi
wandb login
```

## Run

Choose one command on a dedicated node. Startup stops Ray, SGLang and Python processes unless running on SkyPilot or using `RAY_API_SERVER_ADDRESS`.

**Full-parameter training**

```bash
bash tasks/countdown/8xh200/qwen3_30b_a3b_base_grpo_countdown.sh
```

**LoRA**

```bash
bash tasks/countdown/8xh200/qwen3_30b_a3b_base_grpo_countdown_lora.sh
```

Each run trains for 250 steps with 32 prompts and eight responses per prompt. Miles applies Qwen’s chat template to each three-shot prompt and caps generation at 128 tokens. At startup and every 25 steps, Miles samples one response for each of the 128 held-out puzzles.

Extra arguments go to Miles. Full training and LoRA use separate W&B groups in `rl-countdown`. Both scripts save rollout data under `/data/rollouts/countdown/` and skip training checkpoints.
