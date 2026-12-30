"""Embedding jobs in the runner: modality config, dispatch and an end-to-end tiny-model run.

The fast tests cover the job validation (modality: embedding, LoRA only, no low precision)
and that ``runner.run`` dispatches embedding jobs to ``run_embedding_job``; the slow test
trains a tiny Qwen3 encoder through the full runner (job.yaml - -
metrics.jsonl - + embedding_config.json + results.json).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from brewery_ai.etf.io import write_records
from brewery_ai.models.registry import get_model
from brewery_ai.models.schema import MethodGuidelines
from brewery_ai.train.config import build_job, validate_job
from brewery_ai.train.embedding import run_embedding_job

EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
TRIPLETS = [{"anchor": f"What is {i} plus {i}?", "positive": str(2 * i), "negative": f"unrelated fact {i}"} for i in range(16)]


def _embedding_job(model, **overrides):
    opts = {"max_seq_len": 64, "effective_batch": 8, "micro_batch_size": 4, "epochs": 2, "learning_rate": 2e-4}
    opts.update(overrides)
    return build_job(
        model=model,
        project="t",
        method="lora",
        objective="sft",
        train_path="data/train.jsonl",
        eval_path=None,
        num_train=len(TRIPLETS),
        bf16=False,
        overrides=opts,
    )


def _status():
    seen = {}
    return SimpleNamespace(seen=seen, set=lambda **kw: seen.update(kw))


def test_build_job_accepts_an_embedding_model():
    job, report = _embedding_job(get_model(EMBED_MODEL))
    assert report["errors"] == [], report["errors"]
    assert job.modality == "embedding" and job.method == "lora" and job.objective == "sft"
    assert job.data.max_seq_len == 64 and job.lora.rank



def test_embedding_jobs_are_lora_only():
    model = get_model(EMBED_MODEL)
    job, report = build_job(
        model=model,
        project="t",
        method="full",
        objective="sft",
        train_path="data/train.jsonl",
        eval_path=None,
        num_train=16,
        bf16=False,
        overrides={"max_seq_len": 64, "effective_batch": 8, "micro_batch_size": 4, "epochs": 2},
    )
    assert any("not allowed" in e for e in report["errors"])

    job, report = _embedding_job(model)
    job.method = "full"  # safety net: validate_job itself refuses non-LoRA embedding jobs
    relaxed = model.model_copy(update={"guidelines": model.guidelines.model_copy(update={"full": MethodGuidelines(allowed=True)})})
    errors, _ = validate_job(job, relaxed)
    assert any("embedding training uses a LoRA adapter" in e for e in errors)


def test_embedding_jobs_reject_low_precision():
    job, report = _embedding_job(get_model(EMBED_MODEL), precision="fp8")
    assert any("precision is for text training" in e for e in report["errors"])


def test_run_embedding_job_rejects_a_missing_dataset(tmp_path):
    job, report = _embedding_job(get_model(EMBED_MODEL))
    assert report["errors"] == [], report["errors"]
    with pytest.raises(FileNotFoundError):
        run_embedding_job(job, tmp_path, _status())


def test_run_embedding_job_rejects_a_dataset_without_embedding_records(tmp_path):
    job, report = _embedding_job(get_model(EMBED_MODEL))
    assert report["errors"] == [], report["errors"]
    (tmp_path / "data").mkdir()
    write_records(tmp_path / "data/train.jsonl", [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}])
    with pytest.raises(ValueError, match="embedding"):
        run_embedding_job(job, tmp_path, _status())


def test_runner_dispatches_embedding_jobs(tmp_path, monkeypatch):
    from brewery_ai.train import embedding as emb_mod
    from brewery_ai.train import runner

    job, report = _embedding_job(get_model(EMBED_MODEL))
    assert report["errors"] == [], report["errors"]
    run_dir = tmp_path / "run"
    (run_dir / "data").mkdir(parents=True)
    write_records(run_dir / "data/train.jsonl", TRIPLETS)
    job.job_id = "emb-dispatch"
    job.save(run_dir / "job.yaml")

    calls = []

    def fake_run_embedding_job(j, rd, status, resume=False):
        calls.append((j.job_id, rd, resume))
        status.set(state="training", step=1)
        return {"metrics": {"embedding_steps": 1, "embedding_loss": 0.5}, "stopped": False}

    monkeypatch.setattr(emb_mod, "run_embedding_job", fake_run_embedding_job)
    assert runner.run(run_dir / "job.yaml") == 0
    assert calls == [("emb-dispatch", run_dir, False)]
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert status["final_metrics"]["embedding_steps"] == 1


@pytest.mark.slow
def test_embedding_job_trains_end_to_end(tmp_path, tiny_model_dir):
    from brewery_ai.models.registry import from_snapshot, snapshot
    from brewery_ai.train.metrics import read_metrics
    from brewery_ai.train.runner import run

    snap = snapshot(get_model(EMBED_MODEL))
    snap["variants"][0].update(id=str(tiny_model_dir), label="tiny-embedding", params_b=0.01, layers=2, hidden=64, intermediate=128, heads=4, kv_heads=2, head_dim=16)
    model = from_snapshot(snap)
    job, report = _embedding_job(model)
    assert report["errors"] == [], report["errors"]
    run_dir = tmp_path / "emb-run"
    (run_dir / "data").mkdir(parents=True)
    write_records(run_dir / "data/train.jsonl", TRIPLETS)
    job.job_id = "emb-e2e"
    job.save(run_dir / "job.yaml")

    assert run(run_dir / "job.yaml") == 0
    final = run_dir / "final"
    assert (final / "adapter_config.json").exists() and (final / "adapter_model.safetensors").exists()
    cfg = json.loads((final / "embedding_config.json").read_text(encoding="utf-8"))
    assert cfg["pooling"] == "last" and cfg["samples"] == 16 and cfg["steps"] == 8
    rows = read_metrics(run_dir)
    assert [r["step"] for r in rows] == list(range(1, 9)) and all("loss" in r for r in rows)
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert status["final_metrics"]["embedding_steps"] == 8 and "embedding_loss" in status["final_metrics"]
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert results["objective"] == "embedding" and results["data"]["train"] == 16


def test_planned_visits_caps_by_max_steps():
    from brewery_ai.train.embedding import planned_visits

    assert planned_visits(160, 3, 4, None) == 480
    assert planned_visits(160, 3, 4, 6) == 24  # 6 steps x 4 samples per batch
    assert planned_visits(10, 1, 8, 6) == 10  # max_steps above the epoch budget changes nothing
