"""Versioned checkpoint ledger: IDs, atomic writes, pruning protection, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from brewery_ai import cli
from brewery_ai.train.checkpoint import (
    add_checkpoint_entry,
    checkpoint_version_id,
    get_checkpoint_history,
    get_current_version,
    latest_checkpoint,
    ledger_path,
    load_ledger,
    next_version,
    promote_to_released,
    prune_checkpoints,
    save_custom_checkpoint,
    save_ledger,
    set_current_version,
    version_for_checkpoint,
)
from brewery_ai.train.runner import make_checkpoint_ledger_callback


class _FakeModel:
    def save_pretrained(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "adapter_model.safetensors").write_bytes(b"weights")


class _FakeTok:
    def save_pretrained(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "tokenizer.json").write_text("{}", encoding="utf-8")


def test_version_ids_are_deterministic_and_increment_patch(tmp_path):
    assert checkpoint_version_id("qwen", "Qwen/Qwen3-0.6B", 1, 2, 3) == "qwen:Qwen/Qwen3-0.6B@1.2.3"
    with pytest.raises(ValueError):
        checkpoint_version_id("", "Qwen/Qwen3")
    with pytest.raises(ValueError):
        checkpoint_version_id("qwen", "Qwen/Qwen3", -1, 0, 0)
    assert next_version(tmp_path, "qwen", "Qwen/Qwen3-0.6B") == "qwen:Qwen/Qwen3-0.6B@1.0.0"
    add_checkpoint_entry(tmp_path, "qwen:Qwen/Qwen3-0.6B@1.0.0", 10, checkpoint="checkpoint-10")
    assert next_version(tmp_path, "qwen", "Qwen/Qwen3-0.6B") == "qwen:Qwen/Qwen3-0.6B@1.0.1"


def test_ledger_is_atomic_and_corrupt_ledger_fails_closed(tmp_path):
    ledger = {"schema_version": 1, "current": "qwen:base@1.0.0", "versions": {"qwen:base@1.0.0": {"step": 1}}}
    save_ledger(tmp_path, ledger)
    assert load_ledger(tmp_path)["current"] == "qwen:base@1.0.0"
    assert not list((tmp_path / "checkpoints").glob(".*.tmp-*"))
    ledger_path(tmp_path).write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        load_ledger(tmp_path)


def test_custom_checkpoint_records_version_and_reuses_it_on_resume(tmp_path):
    run_dir = tmp_path / "run"
    save_custom_checkpoint(_FakeModel(), _FakeTok(), run_dir, 5, version_profile="qwen", version_base="Qwen/Qwen3")
    state = json.loads((run_dir / "checkpoints" / "checkpoint-5" / "trainer_state.json").read_text(encoding="utf-8"))
    assert state["version_id"] == "qwen:Qwen/Qwen3@1.0.0"
    assert get_current_version(run_dir) == "qwen:Qwen/Qwen3@1.0.0"
    assert get_checkpoint_history(run_dir)[0]["checkpoint"] == "checkpoint-5"
    assert version_for_checkpoint(run_dir, "qwen", "Qwen/Qwen3", "checkpoint-5") == "qwen:Qwen/Qwen3@1.0.0"
    save_custom_checkpoint(_FakeModel(), _FakeTok(), run_dir, 5, version_profile="qwen", version_base="Qwen/Qwen3")
    assert len(get_checkpoint_history(run_dir)) == 1
    save_custom_checkpoint(_FakeModel(), _FakeTok(), run_dir, 6, version_profile="qwen", version_base="Qwen/Qwen3")
    assert get_checkpoint_history(run_dir)[-1]["version_id"] == "qwen:Qwen/Qwen3@1.0.1"


def test_prune_protects_released_and_current_versions(tmp_path):
    run_dir = tmp_path / "run"
    for step in (1, 2, 3, 4):
        (run_dir / "checkpoints" / f"checkpoint-{step}").mkdir(parents=True)
    add_checkpoint_entry(run_dir, "qwen:base@1.0.0", 1, checkpoint="checkpoint-1")
    add_checkpoint_entry(run_dir, "qwen:base@1.0.1", 2, checkpoint="checkpoint-2")
    add_checkpoint_entry(run_dir, "qwen:base@1.0.2", 3, checkpoint="checkpoint-3")
    add_checkpoint_entry(run_dir, "qwen:base@1.0.3", 4, checkpoint="checkpoint-4")
    promote_to_released(run_dir, "qwen:base@1.0.0")
    set_current_version(run_dir, "qwen:base@1.0.1")
    prune_checkpoints(run_dir, 1)
    assert (run_dir / "checkpoints" / "checkpoint-1").is_dir()
    assert (run_dir / "checkpoints" / "checkpoint-2").is_dir()
    assert (run_dir / "checkpoints" / "checkpoint-4").is_dir()
    assert not (run_dir / "checkpoints" / "checkpoint-3").exists()


def test_trainer_callback_records_standard_checkpoint(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints" / "checkpoint-10").mkdir(parents=True)
    job = SimpleNamespace(family="qwen", base_model="Qwen/Qwen3")
    callback = make_checkpoint_ledger_callback(run_dir, job)
    callback.on_save(SimpleNamespace(output_dir=str(run_dir / "checkpoints")), SimpleNamespace(global_step=10), SimpleNamespace())
    assert get_current_version(run_dir) == "qwen:Qwen/Qwen3@1.0.0"
    assert get_checkpoint_history(run_dir)[0]["checkpoint"] == "checkpoint-10"
    callback.on_save(SimpleNamespace(output_dir=str(run_dir / "checkpoints")), SimpleNamespace(global_step=10), SimpleNamespace())
    assert len(get_checkpoint_history(run_dir)) == 1


def test_cli_checkpoint_list_and_promote(tmp_path, capsys):
    run_dir = tmp_path / "run"
    add_checkpoint_entry(run_dir, "qwen:base@1.0.0", 1, checkpoint="checkpoint-1")
    args = cli._parser().parse_args(["checkpoint", "list", str(run_dir)])
    assert cli._checkpoint(args) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["current"] is None and listed["versions"][0]["version_id"] == "qwen:base@1.0.0"
    args = cli._parser().parse_args(["checkpoint", "promote", str(run_dir), "qwen:base@1.0.0"])
    assert cli._checkpoint(args) == 0
    assert get_current_version(run_dir) == "qwen:base@1.0.0"
    assert get_checkpoint_history(run_dir)[0]["status"] == "released"
    args = cli._parser().parse_args(["checkpoint", "promote", str(run_dir), "missing"])
    assert cli._checkpoint(args) == 1


def test_latest_checkpoint_still_works_without_ledger(tmp_path):
    import torch

    ckpt = tmp_path / "run" / "checkpoints" / "checkpoint-1"
    ckpt.mkdir(parents=True)
    (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": 1}), encoding="utf-8")
    torch.save({"weight": torch.zeros(1)}, ckpt / "pytorch_model.bin")
    assert latest_checkpoint(tmp_path / "run") == str(ckpt)
