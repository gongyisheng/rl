import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType

import pytest
import torch
from torch import nn

from experiments.lora_pissa import pissa


@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_initialize_weights_uses_principal_singular_component(scale):
    weight = nn.Parameter(torch.tensor([[0., 4., 0.], [1., 0., 0.]]), requires_grad=False)
    lora_a = nn.Parameter(torch.zeros(1, 3))
    lora_b = nn.Parameter(torch.zeros(2, 1))
    original = weight.clone()

    pissa.initialize_weights(weight, lora_a, lora_b, scale)

    delta = scale * (lora_b @ lora_a)
    torch.testing.assert_close(delta, torch.tensor([[0., 4., 0.], [0., 0., 0.]]))
    torch.testing.assert_close(weight + delta, original)
    torch.testing.assert_close(lora_a.norm(), torch.tensor((4 / scale) ** 0.5))
    torch.testing.assert_close(lora_b.norm(), lora_a.norm())
    (weight + delta).sum().backward()
    assert weight.grad is None
    assert lora_a.grad is not None and lora_b.grad is not None
    assert lora_a.grad.abs().sum() > 0 and lora_b.grad.abs().sum() > 0


def test_initialize_weights_reconstructs_bfloat16_base():
    dtype = torch.bfloat16
    weight = nn.Parameter(torch.tensor([[2.3, -1., 3.], [-2., 1.7, 0.5]], dtype=dtype), requires_grad=False)
    lora_a = nn.Parameter(torch.zeros(1, 3, dtype=dtype))
    lora_b = nn.Parameter(torch.zeros(2, 1, dtype=dtype))
    original = weight.float()
    scale = 1.6

    pissa.initialize_weights(weight, lora_a, lora_b, scale)

    delta = scale * (lora_b.float() @ lora_a.float())
    assert weight.dtype == lora_a.dtype == lora_b.dtype == dtype
    torch.testing.assert_close(weight, (original - delta).to(dtype))
    torch.testing.assert_close(weight.float() + delta, original, atol=0.01, rtol=0)


class BridgeLoRALinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_wrap = nn.Linear(3, 2, bias=False).requires_grad_(False)
        self.adapter = nn.Module()
        self.adapter.dim = 1
        self.adapter.alpha = 2
        self.adapter.linear_in = nn.Linear(3, 1, bias=False)
        self.adapter.linear_out = nn.Linear(1, 2, bias=False)
        nn.init.zeros_(self.adapter.linear_out.weight)

    @property
    def weight(self):
        raise AssertionError("The hook must use the stored frozen base")


class OptimizerMasters:
    def __init__(self, layer):
        self.adapter = layer.adapter
        self.snapshots = []

    def reload_model_params(self):
        self.snapshots.append(tuple(parameter.detach().clone() for parameter in self.adapter.parameters()))


@pytest.fixture
def hf_checkpoint_loader(tmp_path, monkeypatch):
    base_path = tmp_path / "base"
    base_path.mkdir()
    (base_path / "config.json").write_text("{}")
    args = Namespace(
        load=str(base_path),
        hf_checkpoint=str(base_path),
        megatron_to_hf_mode="bridge",
        lora_type="lora",
        lora_rank=1,
        lora_alpha=2,
        lora_dropout=0.0,
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
        rollout_num_gpus=1,
        rollout_num_gpus_per_engine=1,
        colocate=True,
        offload_rollout=True,
        bf16=True,
    )
    checkpoint = ModuleType("miles.backends.megatron_utils.checkpoint")
    backend = ModuleType("miles.backends.megatron_utils")
    backend.checkpoint = checkpoint
    lora_layers = ModuleType("megatron.bridge.peft.lora_layers")
    lora_layers.LoRALinear = BridgeLoRALinear
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setitem(sys.modules, checkpoint.__name__, checkpoint)
    monkeypatch.setitem(sys.modules, lora_layers.__name__, lora_layers)

    @torch.no_grad()
    def load_checkpoint_hf(ddp_model, optimizer, args, load_path):
        for module in ddp_model[0].modules():
            if isinstance(module, BridgeLoRALinear):
                module.to_wrap.weight.copy_(torch.tensor([[0., 4., 0.], [1., 0., 0.]]))
        if optimizer is not None:
            optimizer.reload_model_params()
        return 0, 0

    checkpoint._load_checkpoint_hf = load_checkpoint_hf
    checkpoint._is_megatron_checkpoint = (
        lambda path: (Path(path) / "latest_checkpointed_iteration.txt").is_file()
    )
    return args, checkpoint


@pytest.mark.parametrize("loader_args", [
    pytest.param(Namespace(backend=Namespace(fp16=False, bf16=True)), id="backend-bf16"),
    pytest.param(Namespace(backend=Namespace(fp16=True, bf16=False)), id="backend-fp16"),
    pytest.param(Namespace(fp16=False, bf16=True), id="legacy-bf16"),
])
def test_hook_initializes_loaded_base_and_refreshes_optimizer_masters(hf_checkpoint_loader, loader_args):
    args, checkpoint = hf_checkpoint_loader
    layer = BridgeLoRALinear()
    optimizer = OptimizerMasters(layer)
    parameters = tuple(layer.parameters())

    pissa.initialize(args)
    result = checkpoint._load_checkpoint_hf(
        ddp_model=[nn.Sequential(layer)], optimizer=optimizer, args=loader_args, load_path=args.load
    )

    assert result == (0, 0)
    assert all(before is after for before, after in zip(parameters, layer.parameters(), strict=True))
    assert len(optimizer.snapshots) == 2
    torch.testing.assert_close(optimizer.snapshots[0][1], torch.zeros(2, 1))
    lora_a, lora_b = optimizer.snapshots[-1]
    torch.testing.assert_close(2 * (lora_b @ lora_a), torch.tensor([[0., 4., 0.], [0., 0., 0.]]))
    torch.testing.assert_close(layer.to_wrap.weight, torch.tensor([[0., 0., 0.], [1., 0., 0.]]))


def test_hook_rejects_model_without_adapters(hf_checkpoint_loader):
    args, checkpoint = hf_checkpoint_loader
    pissa.initialize(args)

    with pytest.raises(RuntimeError, match="LoRA layers"):
        checkpoint._load_checkpoint_hf([nn.Linear(3, 2)], None, args, args.load)


def test_hook_rejects_missing_hf_loader(hf_checkpoint_loader):
    args, checkpoint = hf_checkpoint_loader
    del checkpoint._load_checkpoint_hf

    with pytest.raises(RuntimeError, match="HF checkpoint loader"):
        pissa.initialize(args)


@pytest.mark.parametrize(("name", "value", "message"), [
    ("lora_type", "canonical_lora", "standard Bridge LoRA"),
    ("tensor_model_parallel_size", 2, "single GPU"),
    ("multi_lora_n_adapters", 2, "multi_lora_n_adapters"),
    ("lora_adapter_path", "/adapter", "lora_adapter_path"),
    ("load", "/other_checkpoint", "Hugging Face base"),
    ("requested_load", "/missing_resume_checkpoint", "Hugging Face base"),
    ("use_critic", True, "use_critic"),
    ("use_opd", True, "use_opd"),
    ("kl_coef", 0.1, "kl_coef"),
    ("save", "/output", "save"),
    ("save_hf", "/output", "save_hf"),
    ("offload_rollout", False, "offloaded rollout"),
    ("lora_base_cpu_backup", True, "lora_base_cpu_backup"),
    ("lora_train_only", True, "lora_train_only"),
    ("check_weight_update_equal", True, "original HF base"),
])
def test_rejects_incompatible_settings(hf_checkpoint_loader, name, value, message):
    args, checkpoint = hf_checkpoint_loader
    original_load = checkpoint._load_checkpoint_hf
    setattr(args, name, value)

    with pytest.raises(ValueError, match=message):
        pissa.initialize(args)

    assert checkpoint._load_checkpoint_hf is original_load


def test_rejects_native_checkpoint_in_base_directory(hf_checkpoint_loader):
    args, _ = hf_checkpoint_loader
    (Path(args.load) / "latest_checkpointed_iteration.txt").write_text("1")

    with pytest.raises(ValueError, match="Hugging Face base"):
        pissa.initialize(args)
