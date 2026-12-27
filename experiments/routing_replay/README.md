# Rollout routing replay on DAPO Math 17K

Compare AIME 2024 accuracy for Qwen3-30B-A3B-Base trained on DAPO Math 17K with rank-32 LoRA, GRPO and score centering. With replay off, the trainer selects experts for each token. With replay on, it reuses the experts selected during rollout.

## Setup

Use eight H200s with two for BF16 training and six for FP8 rollouts. Follow the [H200 setup](../../tasks/README.md#h200-setup) for the matching Megatron-LM and SGLang builds. Run from the repository root inside the container using [Miles on `main`](https://github.com/radixark/miles/tree/main).

```bash
upstream=https://github.com/radixark/miles.git
if [[ -d /root/miles/.git ]]; then
    git -C /root/miles fetch "$upstream" main &&
        git -C /root/miles switch --detach FETCH_HEAD
else
    git clone --depth 1 --branch main "$upstream" /root/miles
fi

hf download --repo-type dataset zhuzilin/dapo-math-17k dapo-math-17k.jsonl --local-dir /root/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024
hf download Qwen/Qwen3-30B-A3B-Base --local-dir /root/models/Qwen3-30B-A3B-Base
python3 experiments/prompt_mean/dapo_math_17k/prepare_aime.py
if [[ ! -d /root/models/Qwen3-30B-A3B-Base-FP8-Experts ]]; then
    OMP_NUM_THREADS=4 python3 tasks/dapo_math_17k/8xh200/prepare_fp8_ckpt.py
fi
wandb login
```

## Run

Run 250 steps with replay off, then 250 with replay on (`--use-rollout-routing-replay`). Both runs receive the same extra arguments and evaluate AIME 2024 at startup and every 25 steps with 16 responses per problem.

Use a dedicated environment. Each run stops Ray, SGLang and Python processes unless running on SkyPilot or with `RAY_API_SERVER_ADDRESS` set.

```bash
bash experiments/routing_replay/dapo_math_17k/run.sh
```
