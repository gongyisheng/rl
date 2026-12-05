# LoRA initialization

Compare normal LoRA initialization with [PiSSA](https://arxiv.org/abs/2404.02948) for Qwen2.5-3B with score centering and masked importance sampling (MIS) on [GSM8K](../../tasks/gsm8k) and [DAPO Math 17K](../../tasks/dapo_math_17k). Both arms use Bridge all-linear LoRA with rank and alpha 32, zero dropout, learning rate `1e-5`, and seed 42.

Training uses temperature `1`, top-p `0.95`, and top-k `32`. Miles stores up to 128 sampling
candidates per token so support replay can include ties at the top-k cutoff. GRPO subtracts
the group mean reward without dividing by the reward standard deviation. MIS keeps importance
ratios in `[0.5, 5.0]` and sets the weight to zero outside that range.

Use Miles with an SGLang build that supports native `return_sampling_mask`. Training rollouts
need both `output_token_sampling_mask` and aligned `output_token_sampling_logprobs` for replay.

GSM8K and AIME evaluation both use top-p `0.95` and top-k `32`.

The normal arm uses Miles' Xavier A and zero B. Miles has no native PiSSA flag in the version used here. The PiSSA arm sets `--custom-megatron-init-path experiments.lora_pissa.pissa.initialize`. After loading the Hugging Face base, the hook uses exact FP32 SVD to put each adapted matrix's leading singular components into the trainable factors and subtracts their scaled contribution from the frozen base. The initial effective weights are preserved up to rounding. The decomposition uses Bridge's fused QKV and gate/up matrices. Exact SVD adds startup time and GPU memory use. [Miles LoRA defaults](https://github.com/radixark/miles/blob/3005bad50321ebd09d51fbe9f7cc6d9e6287b053/miles/backends/megatron_utils/lora/utils.py) · [Bridge LoRA layers](https://github.com/radixark/Megatron-Bridge/blob/8cd3466d14d2337c8492827b3712482c2b3e4866/src/megatron/bridge/peft/lora_layers.py)

Both arms start fresh on one GPU and disable checkpoint saving because Miles adapter checkpoints omit the PiSSA residual base. Offloaded, colocated rollout engines receive the residual base together with the adapter weights. [Miles weight sync](https://github.com/radixark/miles/blob/3005bad50321ebd09d51fbe9f7cc6d9e6287b053/miles/backends/training_utils/weight_update/protocols/cuda_ipc.py)

After the task setup, run one pair at a time from the repository root.

```bash
bash experiments/lora_pissa/gsm8k/run.sh
bash experiments/lora_pissa/dapo_math_17k/run.sh
```

Run the initialization tests on CPU.

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q experiments/lora_pissa/test_pissa.py
```
