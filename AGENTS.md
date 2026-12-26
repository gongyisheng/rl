# Repository Structure

- `experiments/<experiment>/`: experiment variants and parameter sweeps.
- `tasks/<task>/` contains the task README and shared code. Group training scripts under `tasks/<task>/<hardware>/` using `1xpro_6000` or `8xh200`.

# Experiment Scripts

- Before creating an experiment script, read `tasks/<task>/README.md` and the matching training script in `tasks/<task>/<hardware>/`. Use the same model, algorithm, and full/LoRA mode as the canonical starting configuration. If the experiment changes one of these or the target hardware has no matching script, use the closest relevant task baseline. Start from that task script, retaining its argument groups, launch layout, and unchanged settings rather than copying another experiment.
- Change only experiment parameters, required dependent settings, and variant-specific names, output paths, and W&B identities. Define every swept value once and reuse it consistently.
- Diff each new script against its task baseline.
- Validate every new or modified `.sh` script with `bash -n` without launching training.

# READMEs

Keep task and experiment READMEs concise. Include only the purpose, prerequisites, setup and launch commands, and run details needed to use the scripts safely. Link to shared instructions and omit implementation details and repeated explanations.

Use [prompt mean](experiments/prompt_mean/README.md) as the example for experiments.

- Start with a descriptive title and one short paragraph. Name the task, model, training method and evaluation metric. Explain what changes between variants in plain language.
- In `## Setup`, state the GPU requirements and how training and rollouts split the GPUs. Link to the required Miles fork and branch. Show how to clone it or switch an existing checkout to that branch. Include commands to download the required datasets and checkpoints to the paths the scripts use, plus any required login.
- In `## Run`, give the launch command from the repository root. Mention variant order, step count, how extra arguments are forwarded and any process cleanup that could affect other jobs.
- Use copyable Bash blocks and keep commands in sync with the scripts. Leave out parameter tables, tuning history, benchmark results and troubleshooting notes unless requested.

# Rules

- Name training scripts `<model>_<algo>_<task>[_<variant>...].sh`, using lowercase fields separated by underscores. Full-parameter training is implicit: omit `full` from script and W&B names. Include `lora` in both for LoRA runs and put parameter values last, e.g. `lora_lr_1e-5`.
- In each experiment's `run.sh`, loop over parameter values, using nested loops for multiple sweep axes, construct script names, and run them sequentially. Resolve script paths relative to `run.sh`.
- Add a usage comment after each `run.sh` shebang, e.g. `# Usage: nohup bash experiments/lora_lr/run.sh > logs/lora_lr.log 2>&1 &`.
- Do not save checkpoints for full-parameter RL runs; omit checkpoint-saving arguments and checkpoint output-directory setup.
- Use distinct W&B groups for each variant and distinct checkpoint directories when checkpoint saving is enabled.
- Keep each task's `README.md` launch commands and configuration summary in sync with its scripts.
- In every training script, after the shebang use this order: environment exports, process cleanup, `set -ex`, argument and path setup, then launch:

  ```bash
  export FLASHINFER_DISABLE_VERSION_CHECK=1
  export GPUS_PER_NODE=1
  # will prevent ray from buffering stdout/stderr
  export PYTHONUNBUFFERED=1
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

  # for rerun the task
  pkill sglang
  ray stop --force
  sleep 5 # Wait for processes to terminate gracefully
  # Force kill any remaining processes.
  # Note: `pkill -9 python` is broad and can be risky.
  pkill -9 sglang
  pkill -9 ray
  pkill -9 python

  set -ex
  ```

  After `set -ex`, define experiment parameters such as `learning_rate`; run variables and paths (including `rollout_run_dir`, `SCRIPT_DIR`, `REPO_ROOT`, and `MILES_ROOT` as needed); and `ckpt_base_dir` and `ckpt_run_dir` when checkpoint saving is enabled. Load `MODEL_ARGS_LINE` and `MODEL_ARGS`, and set up the remaining argument arrays. Keep all path resolution and parameter initialization in this section. Hardcode `ckpt_base_dir` to the appropriate experiment path; no `OUTPUT_DIR` fallback is needed. Miles creates checkpoint directories, so omit checkpoint `mkdir` commands.

  Do not enable `-e` until after cleanup because a missing process is expected. Each sequential `run.sh` child performs this cleanup before it begins; `pkill -9 python` assumes a dedicated training environment.
