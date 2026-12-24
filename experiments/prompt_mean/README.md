# Prompt mean vs. token mean

Test how [loss aggregation](https://github.com/gongyisheng/miles/blob/feat/prompt-mean-loss/examples/infra_features/score_centering/README.md) affects AIME 2024 accuracy. Both runs start from the post-trained [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) checkpoint and train LoRA adapters on [DAPO Math 17K](../../tasks/dapo_math_17k/README.md).

- **Token mean** (baseline) gives each unmasked response token equal weight across the batch.
- **Prompt mean** averages the unmasked tokens across all eight responses to each prompt, then gives each nonempty prompt equal weight.

Both runs use GRPO with score centering and masked importance sampling (0.5–5.0). They subtract each group's mean reward without dividing by its standard deviation. DAPO still filters out groups with identical rewards.

Each run takes 500 steps with 32 prompts × 8 responses per step. As in the [30B reference](../score_centering_seq/README.md), two GPUs train and six generate rollouts asynchronously. Training uses BF16 weights and [unpacked microbatches of one](https://github.com/gongyisheng/miles/blob/feat/prompt-mean-loss/scripts/run_qwen3_5_35b_a3b_lora.py). SGLang uses the [official FP8 checkpoint](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8) for rollouts.

Training and rollout both use TP 1 and EP 1. The async buffer capacity factor and maximum weight staleness both default to 16. Each variant logs to a separate group in the `prompt-mean-loss` W&B project.

Each routed expert has its own rank-32 LoRA matrices. Checkpoints with shared outer matrices are incompatible. Miles uses single-turn generation with the checkpoint's chat template. It produced the same prompt tokens as Qwen3.5 TITO on all 17,398 DAPO and 30 AIME problems.

## SGLang rollouts

Each H200 serves one adapter with 4,096-token prefill chunks. `ROLLOUT_REQUESTS_PER_ENGINE` defaults to 608 and sets the client, running request, recurrent state and decode graph limits together. Six engines allow 3,648 in-flight samples by default.

In a 210-second DAPO benchmark on SGLang `6840aa6`, median decode throughput rose from 10,474 to 11,157 tokens/s per H200 compared with 512 requests, eight adapter slots and 8,192-token prefill chunks. Both configurations used a synthetic per-expert adapter and recorded sampling probabilities. The measurement excludes warmup, training and weight updates.

At 768 requests, decoding was faster but the KV cache held only 5,573 tokens per request on average. At 608 it held 8,694, enough for a typical prompt plus the 8,192-token response cap. A separate stress test completed all 608 requests with zero retractions using DAPO prompts extended by 7,936 input tokens and 256 generated tokens each.

## Run

Use [Miles `feat/prompt-mean-loss`](https://github.com/gongyisheng/miles/tree/feat/prompt-mean-loss) at `/root/miles` and download the [datasets](../../tasks/dapo_math_17k/README.md#dataset). Run the token baseline followed by prompt mean from the RL repository root.

Use a dedicated container. Each script stops Ray, SGLang and Python processes before launch unless it detects SkyPilot or you set `RAY_API_SERVER_ADDRESS`.

```bash
hf download Qwen/Qwen3.5-35B-A3B --local-dir /root/models/Qwen3.5-35B-A3B
hf download Qwen/Qwen3.5-35B-A3B-FP8 --local-dir /root/models/Qwen3.5-35B-A3B-FP8
bash experiments/prompt_mean/dapo_math_17k/run.sh
```

Extra arguments to `run.sh` apply only to the token baseline, so you can resume it and start prompt mean from the original checkpoint.
