from __future__ import annotations

import json
import random

import torch
from safetensors.torch import save_file

from brewery_ai.train.checkpoint import (
    capture_rng_state,
    checkpoint_complete,
    latest_checkpoint,
    load_model_checkpoint,
    restore_rng_state,
)


def _marker(path, step: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")


def _write_state(path, *, scheduler: bool = True) -> None:
    torch.save({"state": {}, "param_groups": [{}]}, path / "optimizer.pt")
    if scheduler:
        torch.save({}, path / "scheduler.pt")
    torch.save({"python": [], "torch": torch.zeros(1, dtype=torch.uint8)}, path / "rng_state.pth")


def test_marker_only_is_not_resumable(tmp_path):
    complete = tmp_path / "checkpoints" / "checkpoint-10"
    _marker(complete, 10)
    assert latest_checkpoint(tmp_path) is None

    save_file({"weight": torch.zeros(1)}, str(complete / "model.safetensors"))
    assert latest_checkpoint(tmp_path) == str(complete)


def test_sharded_full_model_checkpoint_is_supported(tmp_path):
    ckpt = tmp_path / "checkpoints" / "checkpoint-20"
    _marker(ckpt, 20)
    save_file({"a": torch.zeros(2)}, str(ckpt / "model-00001-of-00002.safetensors"))
    save_file({"b": torch.ones(2)}, str(ckpt / "model-00002-of-00002.safetensors"))
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    assert latest_checkpoint(tmp_path) == str(ckpt)

    # A missing/truncated shard must not make the checkpoint look resumable.
    (ckpt / "model-00002-of-00002.safetensors").write_bytes(b"truncated")
    assert latest_checkpoint(tmp_path) is None


def test_full_model_weights_are_restored(tmp_path):
    source = torch.nn.Linear(3, 2)
    target = torch.nn.Linear(3, 2)
    with torch.no_grad():
        target.weight.zero_()
        target.bias.zero_()
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    save_file(source.state_dict(), str(ckpt / "model.safetensors"))

    load_model_checkpoint(target, ckpt)
    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.bias, source.bias)


def test_exact_resume_state_is_opt_in_for_discovery(tmp_path):
    ckpt = tmp_path / "checkpoints" / "checkpoint-1"
    _marker(ckpt, 1)
    save_file({"weight": torch.zeros(1)}, str(ckpt / "model.safetensors"))
    assert latest_checkpoint(tmp_path) == str(ckpt)
    assert latest_checkpoint(tmp_path, require_training_state=True) is None
    _write_state(ckpt)
    assert latest_checkpoint(tmp_path, require_training_state=True) == str(ckpt)


def test_scheduler_absent_is_still_complete(tmp_path):
    ckpt = tmp_path / "checkpoints" / "checkpoint-1"
    _marker(ckpt, 1)
    save_file({"weight": torch.zeros(1)}, str(ckpt / "model.safetensors"))
    _write_state(ckpt, scheduler=False)
    # A checkpoint saved without a scheduler has no scheduler.pt and is still
    # complete; the presence check lives in load_training_state, which skips
    # scheduler.pt when scheduler is None.
    assert latest_checkpoint(tmp_path, require_training_state=True) == str(ckpt)


def test_trainer_numpy_rng_state_is_accepted(tmp_path):
    import numpy as np

    ckpt = tmp_path / "checkpoint"
    _marker(ckpt, 1)
    save_file({"weight": torch.zeros(1)}, str(ckpt / "model.safetensors"))
    _write_state(ckpt)
    torch.save(
        {"python": (3, (1, 2), None), "numpy": np.random.get_state(), "torch": torch.zeros(1, dtype=torch.uint8)},
        ckpt / "rng_state.pth",
    )
    assert checkpoint_complete(ckpt, require_training_state=True) is True


def test_corrupt_newest_state_falls_back_to_older_checkpoint(tmp_path):
    older = tmp_path / "checkpoints" / "checkpoint-1"
    newer = tmp_path / "checkpoints" / "checkpoint-2"
    for ckpt, step in ((older, 1), (newer, 2)):
        _marker(ckpt, step)
        save_file({"weight": torch.zeros(1)}, str(ckpt / "model.safetensors"))
        _write_state(ckpt)
    (newer / "optimizer.pt").write_bytes(b"not a torch checkpoint")
    assert latest_checkpoint(tmp_path, require_training_state=True) == str(older)


def test_rng_state_roundtrip():
    random.seed(123)
    torch.manual_seed(123)
    saved = capture_rng_state()
    expected_random = random.random()
    expected_torch = torch.rand(3)
    random.random()
    torch.rand(3)
    restore_rng_state(saved)
    assert random.random() == expected_random
    assert torch.equal(torch.rand(3), expected_torch)


def test_full_reference_does_not_deepcopy():
    from types import SimpleNamespace

    from brewery_ai.train.grpo import grpo_reference

    class NoCopy:
        def __deepcopy__(self, memo):
            raise AssertionError("full-model reference must not allocate a deep copy")

    job = SimpleNamespace(method="full", grpo=SimpleNamespace(kl_beta=0.04))
    assert grpo_reference(NoCopy(), job) == (None, False)


def test_zero_groups_have_no_learning_signal():
    from brewery_ai.train.grpo import _default_save_every, summarize_spread

    assert _default_save_every(3) == 25
    assert _default_save_every(200) == 50
    result = summarize_spread([], [])
    assert result["dead"] is True
    assert "no GRPO groups" in result["reason"]
