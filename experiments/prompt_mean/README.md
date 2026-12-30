# Token, prompt and rollout mean on math and Reverse Text

Train Qwen3-30B-A3B-Base with asynchronous GRPO and LoRA on [DAPO Math 17K](../../tasks/dapo_math_17k/README.md), [INTELLECT-3 RL Math](../../tasks/intellect_3_rl_math/README.md) or a mix of DAPO and [Reverse Text](../../tasks/reverse_text/README.md). The variants weight each unmasked token, prompt or response equally. Compare AIME 2024 accuracy and, for the mixed sweep, Reverse Text exact-match accuracy.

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
wandb login
```

For DAPO or the mixed sweep, download DAPO Math 17K.

```bash
hf download --repo-type dataset zhuzilin/dapo-math-17k dapo-math-17k.jsonl --local-dir /root/datasets/dapo-math-17k
```

For the mixed sweep, use the original DAPO and AIME files. Download Reverse Text and prepare a local copy of its training split using DAPO's `label` key. Miles applies Qwen's chat template to both tasks during training and evaluation.

```bash
hf download --repo-type dataset gongyisheng/reverse-text train.jsonl eval.jsonl --local-dir /root/datasets/reverse-text
python3 experiments/prompt_mean/mix_rl/prepare_reverse_text.py
```

For the INTELLECT-3 sweep, download its training data.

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

From the repository root, choose one sweep. Each runs token mean, prompt mean and rollout mean in that order with rollout routing replay. Extra arguments apply only to token mean. Use a dedicated environment. Each script stops Ray, SGLang and Python processes unless running on SkyPilot or using `RAY_API_SERVER_ADDRESS`.

**DAPO Math 17K + Reverse Text**

Train each variant for 250 steps with LoRA rank and alpha both set to 64. Each rollout batch contains 64 prompts with eight responses each, giving a global batch of 512 responses. Miles draws prompts equally from both tasks before filtering. Training allows 8,192 generated tokens for math and 128 for Reverse Text. At startup and every 25 steps, evaluate AIME 2024 with 16 responses per question and Reverse Text with one response per sentence.

Miles saves LoRA checkpoints every 25 steps under `/data/lora/prompt_mean/mix_rl/<run_name>/<run_timestamp>/`.

```bash
bash experiments/prompt_mean/mix_rl/run.sh
```

**Math-only sweeps**

Each runs for 250 steps per variant with rank-32 LoRA and evaluates AIME 2024 at startup and every 100 steps.

**DAPO Math 17K**

```bash
bash experiments/prompt_mean/dapo_math_17k/run.sh
```

**INTELLECT-3 RL Math**

```bash
bash experiments/prompt_mean/intellect_3_rl_math/run.sh
```
