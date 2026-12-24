# Prompt mean vs. token mean

Test how [loss aggregation](https://github.com/gongyisheng/miles/blob/feat/prompt-mean-loss/examples/infra_features/score_centering/README.md) affects AIME 2024 accuracy. Both runs start from the post-trained [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) checkpoint and train LoRA adapters on [DAPO Math 17K](../../tasks/dapo_math_17k/README.md).

- **Token mean** (baseline) gives each unmasked response token equal weight across the batch.
- **Prompt mean** averages the unmasked tokens across all eight responses to each prompt, then gives each nonempty prompt equal weight.

Both runs use GRPO with score centering and masked importance sampling (0.5–5.0). They subtract each group's mean reward without dividing by its standard deviation. DAPO still filters out groups with identical rewards.

Each run takes 500 steps with 32 prompts × 8 responses per step. As in the [30B reference](../score_centering_seq/README.md), two GPUs train and six generate rollouts asynchronously. Training uses BF16 weights and [unpacked microbatches of one](https://github.com/gongyisheng/miles/blob/feat/prompt-mean-loss/scripts/run_qwen3_5_35b_a3b_lora.py). SGLang uses the [official FP8 checkpoint](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8) for rollouts.

Training and rollout both default to EP 1. The async buffer capacity factor and maximum weight staleness both default to 16. Each variant logs to a separate group in the `prompt-mean-loss` W&B project.

## Run

Use [Miles `feat/prompt-mean-loss`](https://github.com/gongyisheng/miles/tree/feat/prompt-mean-loss) at `/root/miles` and download the [datasets](../../tasks/dapo_math_17k/README.md#dataset). Run the token baseline followed by prompt mean from the RL repository root.

Use a dedicated container. Each script stops Ray, SGLang and Python processes before launch unless it detects SkyPilot or you set `RAY_API_SERVER_ADDRESS`.

```bash
hf download Qwen/Qwen3.5-35B-A3B --local-dir /root/models/Qwen3.5-35B-A3B
hf download Qwen/Qwen3.5-35B-A3B-FP8 --local-dir /root/models/Qwen3.5-35B-A3B-FP8
bash experiments/prompt_mean/dapo_math_17k/run.sh
```

Extra arguments to `run.sh` apply only to the token baseline, so you can resume it and start prompt mean from the original checkpoint.
