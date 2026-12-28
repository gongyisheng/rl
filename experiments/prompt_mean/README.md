# Token, prompt and rollout mean on DAPO Math 17K and INTELLECT-3 RL Math

Compare AIME 2024 accuracy for Qwen3-30B-A3B-Base trained on [DAPO Math 17K](../../tasks/dapo_math_17k/README.md) or [INTELLECT-3 RL Math](../../tasks/intellect_3_rl_math/README.md) with asynchronous GRPO and rank-32 LoRA. The variants weight each unmasked token, prompt or response equally.

## Setup

Use eight H200s with two for BF16 training and six for FP8 rollouts. Use [Miles on `feat/prompt-mean-loss`](https://github.com/gongyisheng/miles/tree/feat/prompt-mean-loss) and [SGLang with sampling masks](https://github.com/sgl-project/sglang/tree/6840aa640ded75028bd81ac2d4415d98593981e3). Run from the RL repository root.

```bash
fork=https://github.com/gongyisheng/miles.git
branch=feat/prompt-mean-loss
if [[ -d /root/miles/.git ]]; then
    git -C /root/miles fetch "$fork" "$branch" && git -C /root/miles switch --detach FETCH_HEAD
else
    git clone --depth 1 --branch "$branch" "$fork" /root/miles
fi

hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024
hf download Qwen/Qwen3-30B-A3B-Base --local-dir /root/models/Qwen3-30B-A3B-Base
python3 experiments/prompt_mean/dapo_math_17k/prepare_aime.py
wandb login
```

Download the training dataset for your sweep.

```bash
hf download --repo-type dataset zhuzilin/dapo-math-17k dapo-math-17k.jsonl --local-dir /root/datasets/dapo-math-17k
```

```bash
hf download --repo-type dataset gongyisheng/intellect-3-rl-math intellect-3-rl-math.jsonl --local-dir /root/datasets/intellect-3-rl-math
```

Prepare the FP8 experts once and apply the [Megatron Bridge patch](megatron_bridge.patch) once per environment.

```bash
OMP_NUM_THREADS=4 python3 tasks/dapo_math_17k/8xh200/prepare_fp8_ckpt.py
bridge_root=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("megatron.bridge").origin).resolve().parents[2])')
git -C "$bridge_root" apply -p2 "$PWD/experiments/prompt_mean/megatron_bridge.patch"
```

## Run

From the repository root, choose one dataset. The sweep runs token mean, prompt mean and rollout mean in that order for 1,000 steps per variant. Miles evaluates AIME 2024 at startup and every 100 steps. Extra arguments apply only to token mean.

Both sweeps enable rollout routing replay (`--use-rollout-routing-replay`) so training uses the experts selected during rollouts.

Use a dedicated environment. Each script stops Ray, SGLang and Python processes unless running on SkyPilot or using `RAY_API_SERVER_ADDRESS`.

**DAPO Math 17K**

```bash
bash experiments/prompt_mean/dapo_math_17k/run.sh
```

**INTELLECT-3 RL Math**

```bash
bash experiments/prompt_mean/intellect_3_rl_math/run.sh
```
