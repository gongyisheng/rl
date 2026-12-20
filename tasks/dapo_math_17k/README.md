# DAPO Math 17K

Train Qwen2.5-3B or Qwen3-4B-Base with DAPO on DAPO Math 17K and evaluate on AIME 2024. Set up the [container](../../README.md#environment), then run these commands from the repository root inside it.

## Dataset

```bash
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024
```

## Setup

```bash
# codex
curl -fsSL https://chatgpt.com/codex/install.sh | sh

# env
TE_SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
MAX_JOBS=4 CPATH="${TE_SITE_PACKAGES}/nvidia/cudnn/include:${TE_SITE_PACKAGES}/nvidia/nccl/include${CPATH:+:${CPATH}}" python -m pip install --upgrade --no-cache-dir --no-build-isolation --no-deps "transformer_engine==2.18.0" "transformer_engine_cu13==2.18.0" "transformer_engine_torch==2.18.0"

wandb login
```

## Training

Training sets `WANDB_CONSOLE=off` and `WANDB_X_DISABLE_STATS=true` to disable console capture and system metrics. W&B still logs training and evaluation metrics.

### Qwen2.5 3B

```bash
hf download Qwen/Qwen2.5-3B --local-dir /root/models/Qwen2.5-3B
```

LoRA fine-tuning:

```bash
bash tasks/dapo_math_17k/qwen25_3b_dapo_dapo_math_17k_lora.sh
```

Full fine-tuning:

```bash
bash tasks/dapo_math_17k/qwen25_3b_dapo_dapo_math_17k.sh
```

All four task scripts use `tasks.dapo_math_17k.rewards.deepscaler`.
Training rewards correct boxed answers only when the response contains more than
boxed results, common answer labels (such as `Answer:` or `The final answer is`),
and formatting. Bare answers such as `Answer: \boxed{42}` receive zero training
reward even when correct. The gate ignores Qwen's `<|endoftext|>` and `<|im_end|>`
markers when Miles includes them in responses. Empty thinking tags do not bypass
the gate. A derivation inside thinking tags or ordinary text remains eligible
for correctness reward.
There is no minimum response length, and this narrow format check does not verify
the reasoning or prevent filler from bypassing it.

The callback returns `reward` (gated correctness), `accuracy` (raw correctness),
and `answer_only` (0 or 1). `--reward-key reward` applies the gate before dynamic
sampling and advantage calculation; `--eval-reward-key accuracy` keeps AIME scoring
based on correctness alone. These fields are also retained in saved rollout
rewards for inspection. Groups with all-zero gated rewards are filtered out, so
frequent answer-only responses can increase the sampling needed to fill a batch.
The shared `deepscaler` callback also applies this gate in DAPO Math 17K
experiments. Direct callers select the same training and evaluation reward keys;
length-control variants apply their length penalty to the gated reward while
retaining raw correctness for accuracy reporting.

Reward tests:

```bash
python -m pytest -q tasks/dapo_math_17k/test_rewards.py
```

### Qwen3 4B Base

```bash
hf download Qwen/Qwen3-4B-Base --local-dir /root/models/Qwen3-4B-Base
```

Use the downloaded base model at `/root/models/Qwen3-4B-Base`:

```bash
bash tasks/dapo_math_17k/qwen3_4b_base_dapo_dapo_math_17k.sh
bash tasks/dapo_math_17k/qwen3_4b_base_dapo_dapo_math_17k_lora.sh
```

Run one variant at a time. The Base tokenizer includes a [chat template](https://huggingface.co/Qwen/Qwen3-4B-Base/blob/main/tokenizer_config.json), and the [model card](https://huggingface.co/Qwen/Qwen3-4B-Base) identifies its training stage as pretraining. Both variants omit `--apply-chat-template` and use the same `tasks.dapo_math_17k.rewards.deepscaler` adapter as Qwen2.5-3B, with the training-only gate described above and no requirement for thinking tags. Rollouts use temperature `1` and a `16384`-token response cap; evaluation uses temperature `1` and a `32768`-token cap. Both scripts set `--rollout-max-context-len 32768`, which Miles also applies to evaluation requests, so each prompt plus response stays within the Base model's [32768-token context window](https://huggingface.co/Qwen/Qwen3-4B-Base/blob/main/config.json). Keep this at `32768`: setting it to `16384` would subtract prompt tokens from the intended `16384`-token rollout response budget. It also prevents SGLang from rejecting evaluation requests with HTTP 400 when prompt tokens plus the 32768-token output cap exceed the context window; repeated failures can then surface as router HTTP 503 errors. Evaluation omits the top-p/top-k overrides, inheriting unrestricted rollout sampling (top-p `1`, top-k `-1`).

The Qwen2.5 baselines supply the remaining DAPO settings: 250 rollouts, 32 prompts × 8 responses per rollout, and global batch size 256. Both Qwen3 variants evaluate on AIME 2024 every 10 rollouts with 16 responses per problem and use activation recomputation and 512-token log-probability chunks for long responses. Full fine-tuning uses learning rate `1e-6` and saves no checkpoints. LoRA uses rank/alpha `32`, learning rate `1e-5`, and saves every 10 rollouts under a unique run directory in `/data/lora/dapo_math_17k/qwen3_4b_dapo_dapo_math_17k_lora/`.

Both Qwen3 variants use SGLang memory fraction `0.75` and at most `32` running requests to reduce KV-cache pressure during long responses. The training batch remains 32 prompts × 8 responses, with global batch size 256.

Full training parks the paused actor on local NVMe under `/data/offload/dapo_math_17k/qwen3_4b_dapo_dapo_math_17k/current/`, freeing GPU memory for long responses without retaining a full actor copy in system RAM. It also streams the FP32 optimizer state from NVMe, so Adam's moments do not exhaust GPU memory on later updates. These are temporary offload files, not checkpoints. LoRA retains the baseline CPU offload.

[Miles disk offload](https://github.com/radixark/miles/blob/main/docs/advanced/disk-offload.md) reuses actor backup files and optimizer buckets each step, so scratch usage should settle after initialization rather than grow with the rollout count. Forced termination can bypass exit cleanup. The full script reuses the `current/` scratch directory after stopping previous training processes, allowing Miles to reclaim its rank directories at startup instead of accumulating timestamped directories across restarts. Run only one instance at a time. Older timestamped scratch directories are not reclaimed by this change; remove them only after their training processes have stopped. Never delete the active scratch files, which contain live training state.

To locate disk growth during a run, compare these directory sizes over time:

```bash
du -sh /data/offload/dapo_math_17k/qwen3_4b_dapo_dapo_math_17k/* \
  /data/rollouts/dapo_math_17k/qwen3_4b_dapo_dapo_math_17k /tmp/ray
df -h /data /tmp
```

Debug dumps deliberately accumulate: `--save-debug-rollout-data` saves each rollout/evaluation plus dashboard data under `/data/rollouts/`. If those records are unnecessary, remove that argument from `ROLLOUT_ARGS` before launching; this disables future dumps without changing disk offload. Ray logs under `/tmp/ray` are another independent source of growth. If the active offload directory itself keeps growing after initialization, inspect its files and the installed Miles/torch_memory_saver version rather than deleting live files.

For a short validation run, retain global batch size 256 and 32 accepted prompt groups × 8 responses. Run two optimizer steps followed by one evaluation, using 2 responses per AIME problem (60 responses total):

```bash
mkdir -p logs/qwen3_4b_validation
WANDB_MODE=offline bash tasks/dapo_math_17k/qwen3_4b_base_dapo_dapo_math_17k.sh \
  --debug-exit-after-rollout 2 \
  --n-samples-per-eval-prompt 2 --skip-eval-before-train --eval-interval 2 \
  > logs/qwen3_4b_validation/full.log 2>&1

WANDB_MODE=offline bash tasks/dapo_math_17k/qwen3_4b_base_dapo_dapo_math_17k_lora.sh \
  --debug-exit-after-rollout 2 \
  --n-samples-per-eval-prompt 2 --skip-eval-before-train --eval-interval 2 \
  --save-interval 2 > logs/qwen3_4b_validation/lora.log 2>&1
```

These commands retain the production response limits and sampling settings. Check `rollout/truncated_ratio` and `eval/aime-2024-truncated_ratio` in the logs; each must be below `0.1`. Debug response dumps are saved under `/data/rollouts/dapo_math_17k/` for independent status checks. Both tests evaluate after training; the LoRA test also exercises checkpoint saving.

Historical validation of the former `Qwen/Qwen3-4B` model on one RTX PRO 6000 Blackwell (96 GB), with global batch size 256, used the previous evaluation settings (`38912` tokens, temperature `0.6`, top-p `0.95`, top-k `20`). These results have not been rerun for Qwen3-4B-Base or the current settings:

| Variant | Rollout truncation | Post-training eval truncation |
| --- | --- | --- |
| Full, before enabling optimizer streaming | `6/256 = 0.0234375` | `1/60 = 0.0166667` |
| LoRA | `5/256 = 0.01953125` | `1/60 = 0.0166667` |
| Full with optimizer streaming, recorded rollout replayed | `6/256 = 0.0234375` (same recording) | `2/60 = 0.0333333` (fresh eval) |

The live rollout tests completed one valid optimizer step per variant. A separate full-training test then replayed the exact recorded 256-response batch for two optimizer updates, preserving its original rewards and policy versions, and generated a fresh evaluation after the second update. Both updates had finite gradients and logged actual NVMe optimizer streaming; the second backward pass used about 70 GiB of GPU memory. Replay validates optimizer memory and state continuity, not a new rollout sample.

All three jobs exited successfully. Saved response statuses independently matched the logged truncation metrics, and the LoRA adapter checkpoint was saved successfully. Logs and independent metric reports are under `logs/qwen3_4b_validation/`. These are short validation runs, not a complete 250-rollout training run.
