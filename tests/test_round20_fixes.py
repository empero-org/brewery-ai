"""Round-20 findings: autofit gradient_checkpointing override, auto-batch for preference/KTO
objectives, and `watch --follow` on a crashed run."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

from brewery_ai.etf.render import PreferencePair, Sample
from brewery_ai.models.registry import get_model
from brewery_ai.train import runner  # type: ignore[attr-defined]
from brewery_ai.train.config import build_job


def _make_job(**overrides):
    model = get_model("Qwen/Qwen3-0.6B")
    job, report = build_job(
        model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl",
        eval_path=None, num_train=500, vram_gb=121.6, bf16=True, overrides=overrides,
    )
    return job, report


# --- autofit must size the batch with the gradient_checkpointing the job will run with --------


def test_gradient_checkpointing_override_reaches_autofit():
    job, report = _make_job(gradient_checkpointing=False)
    assert job.runtime.gradient_checkpointing is False
    assert report["fit"]["gradient_checkpointing"] is False


def test_gradient_checkpointing_override_true_reaches_autofit():
    job, report = _make_job(gradient_checkpointing=True)
    assert job.runtime.gradient_checkpointing is True
    assert report["fit"]["gradient_checkpointing"] is True


# --- auto_batch_size: the probe must feed the collator the dicts it expects -------------------


def test_probe_features_are_collator_ready():
    from brewery_ai.train.data import KtoCollator, PadCollator, PreferenceCollator

    pair = PreferencePair([1, 2, 3], [1, 2, 3], [4, 5], [4, 5])
    dpo_batch = PreferenceCollator(0)(runner._probe_features([pair]))
    assert dpo_batch["input_ids"].shape == (2, 8)

    sample = Sample([1, 2, 3], [1, 2, 3])
    kto_batch = KtoCollator(0)(runner._probe_features([(sample, True)]))
    assert kto_batch["kto_labels"].tolist() == [1.0]

    sft_batch = PadCollator(0)(runner._probe_features([sample]))
    assert sft_batch["input_ids"].shape == (1, 8)


def test_apply_auto_batch_passes_dicts_to_the_collator(monkeypatch):
    from brewery_ai.train import autobatch

    seen = {}

    def probe(model, collator, items, start, **kw):
        seen["items"] = items
        return 8

    monkeypatch.setattr(autobatch, "auto_batch_size", probe)
    job = SimpleNamespace(
        runtime=SimpleNamespace(auto_batch_size=True, num_gpus=1),
        optim=SimpleNamespace(micro_batch_size=2, grad_accum=8),
        data=SimpleNamespace(max_seq_len=512),
    )
    args = SimpleNamespace(per_device_train_batch_size=2, per_device_eval_batch_size=2, gradient_accumulation_steps=8)
    pair = PreferencePair([1, 2, 3], [1, 2, 3], [4, 5], [4, 5])
    runner.apply_auto_batch(job, args, object(), None, [pair], SimpleNamespace(set=lambda **kw: None))
    assert seen["items"] == [{
        "chosen_input_ids": [1, 2, 3], "chosen_labels": [1, 2, 3],
        "rejected_input_ids": [4, 5], "rejected_labels": [4, 5],
    }]


# --- watch --follow must stop on a crashed (stale) run ----------------------------------------


def test_watch_follow_exits_on_a_crashed_run(tmp_path):
    from brewery_ai.ui import watch as w

    run_dir = tmp_path / "r"
    run_dir.mkdir()
    (run_dir / "status.json").write_text(json.dumps({"state": "training", "pid": 999999, "step": 3, "max_steps": 10}))
    lines = []
    code = w.watch(run_dir, follow=True, sleep=lambda s: None, out=lines.append, max_polls=5)
    assert code == 1
    assert len(lines) == 1
    assert "stale" in lines[0]


def test_watch_follow_exits_on_a_crashed_state(tmp_path):
    from brewery_ai.ui import watch as w

    run_dir = tmp_path / "r"
    run_dir.mkdir()
    (run_dir / "status.json").write_text(json.dumps({"state": "crashed", "pid": os.getpid(), "step": 3, "max_steps": 10}))
    lines = []
    code = w.watch(run_dir, follow=True, sleep=lambda s: None, out=lines.append, max_polls=5)
    assert code == 1
    assert len(lines) == 1
