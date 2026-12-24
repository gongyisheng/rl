# Prompt mean vs. token mean

Compare AIME 2024 accuracy after training Qwen3.5-35B-A3B on DAPO Math 17K with GRPO and rank-32 LoRA. Token mean gives each unmasked token equal weight. Prompt mean averages those tokens across each prompt’s eight responses, then gives each nonempty prompt equal weight.

## Setup

Use a dedicated eight-H200 container. Two GPUs train in BF16 and six generate FP8 rollouts. Use the [Miles fork](https://github.com/gongyisheng/miles/tree/feat/prompt-mean-loss) at `/root/miles`.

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
hf download Qwen/Qwen3.5-35B-A3B --local-dir /root/models/Qwen3.5-35B-A3B
hf download Qwen/Qwen3.5-35B-A3B-FP8 --local-dir /root/models/Qwen3.5-35B-A3B-FP8
wandb login
```

## Run

From the RL repository root, run token mean followed by prompt mean for 500 steps each. Extra arguments apply only to token mean. Outside SkyPilot, the scripts stop Ray, SGLang and Python processes unless `RAY_API_SERVER_ADDRESS` is set.

```bash
bash experiments/prompt_mean/dapo_math_17k/run.sh
```
