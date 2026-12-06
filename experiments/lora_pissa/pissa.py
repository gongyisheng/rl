"""PiSSA initialization for fresh, single-GPU Miles Bridge LoRA runs."""

import logging
import math
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


@torch.no_grad()
def initialize_weights(weight, lora_a, lora_b, scale):
    if weight.ndim != 2 or lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("PiSSA requires dense LoRA weight matrices")
    rank, input_size = lora_a.shape
    if not 0 < rank <= min(weight.shape) or weight.shape != (lora_b.shape[0], input_size) or lora_b.shape[1] != rank:
        raise ValueError("PiSSA requires matching, unsharded base and adapter shapes")
    if weight.requires_grad or not (lora_a.requires_grad and lora_b.requires_grad):
        raise ValueError("PiSSA requires a frozen base weight and trainable adapters")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("PiSSA requires positive finite LoRA scaling")

    original = weight.float()
    left, singular_values, right = torch.linalg.svd(original, full_matrices=False)
    roots = (singular_values[:rank] / scale).sqrt()
    lora_a.copy_(roots[:, None] * right[:rank])
    lora_b.copy_(left[:, :rank] * roots)
    del left, singular_values, right

    # Subtract the contribution of the factors in their stored dtypes.
    weight.copy_(original.addmm(lora_b.float(), lora_a.float(), alpha=-scale))


def initialize(args):
    """Register the Miles custom Megatron initialization hook."""
    if (args.megatron_to_hf_mode != "bridge" or args.lora_type != "lora"
            or args.lora_rank <= 0 or args.lora_alpha <= 0 or args.lora_dropout != 0):
        raise ValueError("PiSSA requires standard Bridge LoRA with positive rank and alpha and zero dropout")

    gpu_sizes = (
        "world_size", "actor_num_nodes", "actor_num_gpus_per_node", "rollout_num_gpus",
        "rollout_num_gpus_per_engine", "tensor_model_parallel_size", "pipeline_model_parallel_size",
        "context_parallel_size", "expert_model_parallel_size", "expert_tensor_parallel_size",
    )
    if any(getattr(args, name, 1) != 1 for name in gpu_sizes):
        raise ValueError("PiSSA requires a single GPU shared by the trainer and rollout engine")
    if not (args.colocate and args.offload_rollout):
        raise ValueError("PiSSA requires colocated, offloaded rollout so Miles resends the residual base")
    if getattr(args, "check_weight_update_equal", False):
        raise ValueError("PiSSA rewrites the original HF base, which --check-weight-update-equal expects to stay equal")

    unsupported = (
        "save", "save_hf", "save_interval", "lora_adapter_path", "non_persistent_ckpt_type",
        "ref_load", "use_kl_loss", "kl_coef", "use_opd", "use_critic", "num_experts", "multi_lora_n_adapters",
        "lora_train_only", "lora_base_cpu_backup", "sglang_enable_weights_cpu_backup", "rollout_external",
        "sglang_config", "prefill_num_servers", "eval_num_gpus", "debug_skip_weight_update",
    )
    for name in unsupported:
        if getattr(args, name, None):
            raise ValueError(f"PiSSA does not support {name}")

    from miles.backends.megatron_utils import checkpoint

    load_hf = getattr(checkpoint, "_load_checkpoint_hf", None)
    is_native = getattr(checkpoint, "_is_megatron_checkpoint", None)
    if not callable(load_hf) or not callable(is_native):
        raise RuntimeError("PiSSA requires the Miles HF checkpoint loader and its native checkpoint check")

    base_path = Path(args.hf_checkpoint).resolve()
    if (not args.load or Path(args.load).resolve() != base_path or not (base_path / "config.json").is_file()
            or is_native(args.load) or is_native(base_path)):
        raise ValueError("PiSSA requires a fresh local Hugging Face base checkpoint")
    requested_load = getattr(args, "requested_load", None)
    if requested_load and Path(requested_load).resolve() != base_path:
        raise ValueError("PiSSA requires loading the Hugging Face base directly")

    from megatron.bridge.peft.lora_layers import LoRALinear

    def load_checkpoint_with_pissa(ddp_model, optimizer, args, load_path):
        if Path(load_path).resolve() != base_path:
            raise ValueError("PiSSA requires loading the Hugging Face base directly")
        result = load_hf(ddp_model, optimizer, args, load_path)
        initialized = 0
        for chunk in ddp_model:
            for module in chunk.modules():
                if isinstance(module, LoRALinear):
                    adapter = module.adapter
                    initialize_weights(module.to_wrap.weight, adapter.linear_in.weight,
                                       adapter.linear_out.weight, adapter.alpha / adapter.dim)
                    initialized += 1
        if not initialized:
            raise RuntimeError("PiSSA found no supported Bridge LoRA layers after loading the HF base")
        # Older Miles loaders pass the Megatron args directly.
        megatron_args = getattr(args, "backend", args)
        if optimizer is not None and (getattr(megatron_args, "fp16", False) or megatron_args.bf16):
            optimizer.reload_model_params()
        logger.info("Initialized %d Bridge LoRA layers with PiSSA", initialized)
        return result

    checkpoint._load_checkpoint_hf = load_checkpoint_with_pissa
