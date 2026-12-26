"""Quantize routed experts in Qwen3 and Qwen3.5 MoE checkpoints on CPU."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


BLOCK = 128
FP8 = torch.float8_e4m3fn
INDEX = "model.safetensors.index.json"


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Store each block as E4M3 values and one FP32 dequantization scale."""
    rows, cols = weight.shape
    blocks = weight.float().view(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
    limit = torch.finfo(FP8).max
    scales = blocks.abs().amax(dim=(1, 3)).clamp_min_(1e-10).div_(limit)
    if not scales.isfinite().all():
        raise ValueError("Non-finite routed expert weight")
    values = blocks.div_(scales[:, None, :, None]).clamp_(-limit, limit).to(FP8)
    return values.view(rows, cols), scales


def convert_shard(source: Path, output: Path, remaining: dict) -> dict[str, int]:
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as shard:
        for key in shard.keys():
            weight = shard.get_tensor(key)
            if key not in remaining:
                tensors[key] = weight
                continue

            shape, projections = remaining.pop(key)
            if weight.shape != shape or weight.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 {shape} for {key}, got {weight.dtype} {weight.shape}")
            if weight.ndim == 2:
                # Qwen3 already stores one matrix per expert and projection.
                tensors[key], tensors[f"{key}_scale_inv"] = quantize(weight)
                continue

            # SGLang maps per-expert gate and up projections back to the two halves of w13.
            prefix = key.rsplit(".", 1)[0]
            for expert_id, expert in enumerate(weight):
                for name, matrix in zip(projections, expert.chunk(len(projections), dim=0), strict=True):
                    path = f"{prefix}.{expert_id}.{name}"
                    tensors[f"{path}.weight"], tensors[f"{path}.weight_scale_inv"] = quantize(matrix)

        save_file(tensors, output, metadata={"format": "pt"})
    return {key: tensor.nbytes for key, tensor in tensors.items()}


def convert(source: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    config = json.loads((source / "config.json").read_text())
    if config["model_type"] not in {"qwen3_moe", "qwen3_5_moe"} or config.get("quantization_config"):
        raise ValueError("Expected an unquantized Qwen3 or Qwen3.5 MoE checkpoint")
    text = config.get("text_config", config)
    experts, hidden, intermediate = text["num_experts"], text["hidden_size"], text["moe_intermediate_size"]
    if hidden % BLOCK or intermediate % BLOCK:
        raise ValueError("Expert dimensions must be multiples of 128")

    remaining = {}
    for layer in range(text["num_hidden_layers"]):
        if config["model_type"] == "qwen3_moe":
            for expert in range(experts):
                prefix = f"model.layers.{layer}.mlp.experts.{expert}"
                remaining[f"{prefix}.gate_proj.weight"] = ((intermediate, hidden), ())
                remaining[f"{prefix}.up_proj.weight"] = ((intermediate, hidden), ())
                remaining[f"{prefix}.down_proj.weight"] = ((hidden, intermediate), ())
        else:
            prefix = f"model.language_model.layers.{layer}.mlp.experts"
            remaining[f"{prefix}.gate_up_proj"] = ((experts, 2 * intermediate, hidden), ("gate_proj", "up_proj"))
            remaining[f"{prefix}.down_proj"] = ((experts, hidden, intermediate), ("down_proj",))

    # SGLang matches these names on dotted module boundaries, including fused linears.
    config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [BLOCK, BLOCK],
        "modules_to_not_convert": [
            "embed_tokens", "lm_head", "self_attn", "linear_attn", "mlp.gate",
            "mlp.shared_expert", "mlp.shared_expert_gate", "visual", "mtp",
        ],
    }
    index = json.loads((source / INDEX).read_text())
    files = sorted(set(index["weight_map"].values()))
    weight_map = {}
    total_size = 0
    # Publish only after every shard has been written successfully.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as tmp:
        stage = Path(tmp)
        for path in source.iterdir():
            if path.is_file() and path.name not in {"config.json", INDEX} and path.suffix != ".safetensors":
                shutil.copy2(path, stage / path.name)
        for i, filename in enumerate(files, 1):
            sizes = convert_shard(source / filename, stage / filename, remaining)
            weight_map.update(dict.fromkeys(sizes, filename))
            total_size += sum(sizes.values())
            print(f"Converted {i}/{len(files)} shards", flush=True)
        if remaining:
            raise ValueError(f"Missing expert weights: {len(remaining)} tensors, including {next(iter(remaining))}")
        index["weight_map"] = weight_map
        index["metadata"]["total_size"] = total_size
        (stage / INDEX).write_text(json.dumps(index, indent=2) + "\n")
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("/root/models/Qwen3-30B-A3B-Base"),
        help="BF16 checkpoint directory. Writes a sibling directory with the suffix -FP8-Experts.",
    )
    base = parser.parse_args().source
    convert(base, base.with_name(f"{base.name}-FP8-Experts"))
