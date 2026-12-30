"""Multi-GPU: strategy selection, interconnect detection, scaling estimates and a 2-GPU smoke test."""

import pytest
import torch

from brewery_ai.hardware.estimate import TrainShape, estimate_hours
from brewery_ai.hardware.gpus import BY_KEY
from brewery_ai.hardware.kernels import interconnect_type
from brewery_ai.models.registry import get_model
from brewery_ai.train.runner import distributed_strategy


def test_distributed_strategy_picks_ddp_or_fsdp():
    assert distributed_strategy("lora", 1.5, 1) == "none"
    assert distributed_strategy("lora", 1.5, 2) == "ddp"
    assert distributed_strategy("qlora", 32.0, 4) == "ddp"
    assert distributed_strategy("lora", 8.0, 2) == "fsdp"
    assert distributed_strategy("full", 1.5, 2) == "fsdp"


def test_interconnect_is_single_with_one_gpu():
    assert interconnect_type(1) == "single"


def test_interconnect_parses_nvlink_from_nvidia_smi(monkeypatch):
    class Done:
        stdout = "GPU0\tX\tNV12\tNV12\nGPU1\tNV12\tX\tNV12\n"

    monkeypatch.setattr("subprocess.run", lambda *a, **k: Done())
    assert interconnect_type(2) == "nvlink"


def test_interconnect_defaults_to_pcie(monkeypatch):
    class Done:
        stdout = "GPU0\tX\tPHB\tSYS\nGPU1\tPHB\tX\tSYS\n"

    monkeypatch.setattr("subprocess.run", lambda *a, **k: Done())
    assert interconnect_type(2) == "pcie"

    def boom(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("subprocess.run", boom)
    assert interconnect_type(2) == "pcie"


def test_interconnect_scales_the_multi_gpu_estimate():
    model = get_model("Qwen/Qwen3-8B")
    tokens = 1_000_000.0
    b200 = BY_KEY["b200"]
    one = estimate_hours(model, TrainShape("lora", seq_len=1024), tokens, b200, num_gpus=1)[0]
    two_pcie = estimate_hours(model, TrainShape("lora", seq_len=1024), tokens, b200, num_gpus=2, interconnect="pcie")[0]
    two_nv = estimate_hours(model, TrainShape("lora", seq_len=1024), tokens, b200, num_gpus=2, interconnect="nvlink")[0]
    assert two_nv == pytest.approx(one / (2 * 0.95), rel=1e-6)
    assert two_pcie == pytest.approx(one / (2 * 0.8), rel=1e-6)
    assert two_nv < two_pcie


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA GPUs")
def test_two_gpu_smoke(tmp_path):
    import subprocess
    import sys

    script = tmp_path / "ddp_smoke.py"
    script.write_text("import torch, torch.distributed as dist\n" "dist.init_process_group('nccl')\n" "x = torch.ones(4, device='cuda')\n" "dist.all_reduce(x)\n" "assert x.sum().item() == 4 * dist.get_world_size()\n" "print('WORLD', dist.get_world_size())\n" "dist.destroy_process_group()\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", str(script)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "WORLD 2" in r.stdout
