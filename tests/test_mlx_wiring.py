"""MLX wiring: backend selection, job validation, runner dispatch and run_mlx_job with a stubbed mlx."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from brewery_ai.models.registry import get_model
from brewery_ai.train import mlx  # type: ignore[attr-defined]
from brewery_ai.train.config import build_job


def _job(model_id="Qwen/Qwen3-8B", objective="sft", method="lora", num_gpus=1, **overrides):
    opts = {"max_seq_len": 512, "effective_batch": 8, "micro_batch_size": 2, "epochs": 1, "learning_rate": 1e-4, "optimizer": "adamw_torch"}
    opts.update(overrides)
    return build_job(model=get_model(model_id), project="t", method=method, objective=objective, train_path="data/train.jsonl", eval_path=None, num_train=64, bf16=False, num_gpus=num_gpus, overrides=opts)


def test_validate_job_accepts_mlx_for_a_small_lora_sft_job():
    job, report = _job(backend="mlx")
    assert report["errors"] == [], report["errors"]
    assert job.runtime.backend == "mlx"


def test_validate_job_rejects_mlx_for_unsupported_jobs():
    _, dpo = _job(objective="dpo", backend="mlx")
    assert any("sft and grpo only" in e for e in dpo["errors"])
    _, big = _job(model_id="Qwen/Qwen3-14B", backend="mlx")
    assert any("8B models" in e for e in big["errors"])
    _, full = _job(method="full", backend="mlx")
    assert any("LoRA only" in e for e in full["errors"])
    _, two = _job(backend="mlx", num_gpus=2)
    assert any("one Mac" in e for e in two["errors"])


def test_resolve_backend_prefers_explicit_choices():
    job, report = _job(backend="mlx")
    assert report["errors"] == []
    assert mlx.resolve_backend(job) == "mlx"
    job.runtime.backend = "torch"
    assert mlx.resolve_backend(job) == "torch"


def test_resolve_backend_auto_needs_apple_silicon_and_mlx(monkeypatch):
    job, _ = _job()
    monkeypatch.setattr(mlx, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(mlx, "mlx_available", lambda: True)
    assert mlx.resolve_backend(job) == "torch"
    monkeypatch.setattr(mlx, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(mlx, "mlx_available", lambda: False)
    assert mlx.resolve_backend(job) == "torch"
    monkeypatch.setattr(mlx, "mlx_available", lambda: True)
    assert mlx.resolve_backend(job) == "mlx"


def test_resolve_backend_auto_skips_jobs_mlx_cannot_run(monkeypatch):
    monkeypatch.setattr(mlx, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(mlx, "mlx_available", lambda: True)
    dpo, _ = _job(objective="dpo")
    assert mlx.resolve_backend(dpo) == "torch"
    big, _ = _job(model_id="Qwen/Qwen3-14B")
    assert mlx.resolve_backend(big) == "torch"
    full, _ = _job(method="full")
    assert mlx.resolve_backend(full) == "torch"
    grpo, _ = _job(objective="grpo")
    assert mlx.resolve_backend(grpo) == "mlx"


def test_run_mlx_job_sft_with_a_stub_backend(tmp_path, monkeypatch):
    job, report = _job(backend="mlx")
    assert report["errors"] == []
    run_dir = tmp_path / "run"
    (run_dir / "data").mkdir(parents=True)
    (run_dir / "data/train.jsonl").write_text("{" + chr(10), encoding="utf-8")
    seen = {}
    monkeypatch.setattr(mlx, "validate_mlx_request", lambda model_id, rank: seen.setdefault("validated", (model_id, rank)))
    monkeypatch.setattr(mlx, "mlx_lora_train_run", lambda model_id, data, out, **kw: seen.update(train=(model_id, data, out, kw)) or {"adapter_path": out, "iters": kw["iters"], "rank": kw["rank"]})
    status = SimpleNamespace(seen={}, set=lambda **kw: status.seen.update(kw))
    outcome = mlx.run_mlx_job(job, run_dir, status)
    assert outcome["stopped"] is False and outcome["metrics"]["mlx_iters"] == 8
    assert seen["validated"][0] == "Qwen/Qwen3-8B" and seen["validated"][1] == job.lora.rank
    model_id, data, out, kw = seen["train"]
    assert data == str(run_dir / "data/train.jsonl") and kw["rank"] == job.lora.rank and kw["quantize"] is False and kw["iters"] == 8
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert results["backend"] == "mlx" and results["metrics"]["mlx_iters"] == 8
    assert status.seen["state"] == "saving"


def test_run_mlx_job_grpo_uses_the_grpo_runner(tmp_path, monkeypatch):
    job, report = _job(objective="grpo", backend="mlx", max_steps=12, learning_rate=1e-5)
    assert report["errors"] == [], report["errors"]
    run_dir = tmp_path / "run"
    (run_dir / "data").mkdir(parents=True)
    (run_dir / "data/train.jsonl").write_text("{" + chr(10), encoding="utf-8")
    seen = {}
    monkeypatch.setattr(mlx, "validate_mlx_request", lambda model_id, rank: None)
    monkeypatch.setattr(mlx, "mlx_grpo_train_run", lambda model_id, data, out, **kw: seen.update(train=kw) or {"adapter_path": out, "iters": kw["iters"]})
    status = SimpleNamespace(set=lambda **kw: None)
    outcome = mlx.run_mlx_job(job, run_dir, status)
    assert seen["train"]["iters"] == 12
    assert outcome["metrics"]["mlx_iters"] == 12 and "mlx_rank" not in outcome["metrics"]


def test_run_mlx_job_raises_when_mlx_is_missing(tmp_path, monkeypatch):
    job, _ = _job(backend="mlx")
    monkeypatch.setattr(mlx, "HAS_MLX", False)
    with pytest.raises(RuntimeError, match="mlx"):
        mlx.run_mlx_job(job, tmp_path, SimpleNamespace(set=lambda **kw: None))


def test_run_mlx_job_needs_the_dataset(tmp_path, monkeypatch):
    job, _ = _job(backend="mlx")
    monkeypatch.setattr(mlx, "validate_mlx_request", lambda model_id, rank: None)
    with pytest.raises(FileNotFoundError):
        mlx.run_mlx_job(job, tmp_path, SimpleNamespace(set=lambda **kw: None))


def test_runner_dispatches_to_mlx(tmp_path, monkeypatch):
    from brewery_ai.train import mlx as mlx_mod
    from brewery_ai.train import runner

    job, report = _job(backend="mlx")
    assert report["errors"] == []
    run_dir = tmp_path / "run"
    (run_dir / "data").mkdir(parents=True)
    (run_dir / "data/train.jsonl").write_text("{" + chr(10), encoding="utf-8")
    job.job_id = "mlx-1"
    job.save(run_dir / "job.yaml")
    calls = []

    def fake_run_mlx_job(j, rd, status, resume=False):
        calls.append(j.job_id)
        status.set(state="training", step=1)
        return {"metrics": {"mlx_iters": 3}, "stopped": False}

    monkeypatch.setattr(mlx_mod, "run_mlx_job", fake_run_mlx_job)
    assert runner.run(run_dir / "job.yaml") == 0
    assert calls == ["mlx-1"]
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed" and status["final_metrics"]["mlx_iters"] == 3


def test_cli_train_has_the_mlx_flag():
    from brewery_ai import cli

    args = cli._parser().parse_args(["train", "job.yaml", "--mlx"])
    assert args.cmd == "train" and args.mlx is True
