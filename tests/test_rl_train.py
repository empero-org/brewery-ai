"""Slow: tiny-CPU training smoke tests for the new preference objectives (kto, orpo).

These exercise the full runner path (data encoding -> dataset/collator -> reference pre-pass ->
trainer -> save) on a 2-layer random Qwen3. They skip without `peft` and run in the CI `slow`
job - the training paths are not verifiable on a machine without the full train stack.
"""

from __future__ import annotations

import json

import pytest

from brewery_ai.etf.io import write_records
from brewery_ai.train.config import build_job
from brewery_ai.train.runner import run

pytestmark = pytest.mark.slow


def _stage(root, model, name, objective, records):
    rd = root / name
    (rd / "data").mkdir(parents=True)
    write_records(rd / "data/train.jsonl", records)
    job, rep = build_job(
        model=model, project="t", method="lora", objective=objective, train_path="data/train.jsonl", eval_path=None,
        num_train=len(records), bf16=False,
        overrides={"max_seq_len": 128, "effective_batch": 4, "micro_batch_size": 2, "optimizer": "adamw_torch", "epochs": 1},
        expert_override=True,
    )
    job.job_id = name
    job.runtime.save_steps = 10_000  # no intermediate checkpoints: keeps the test light
    job.save(rd / "job.yaml")
    return rd / "job.yaml"


def test_kto_trains_on_labelled_answers(tmp_path, tiny_model):
    recs = [
        {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"answer {i}"}], "label": i % 2 == 0}
        for i in range(12)
    ]
    assert run(_stage(tmp_path, tiny_model, "kto", "kto", recs)) == 0


def test_orpo_trains_on_pairs(tmp_path, tiny_model):
    recs = [{"messages": [{"role": "user", "content": f"q{i}"}], "chosen": f"good {i}", "rejected": f"bad {i}"} for i in range(12)]
    assert run(_stage(tmp_path, tiny_model, "orpo", "orpo", recs)) == 0


def test_rm_trains_with_value_head(tmp_path, tiny_model):
    recs = [{"messages": [{"role": "user", "content": f"q{i}"}], "chosen": f"good {i}", "rejected": f"bad {i}"} for i in range(12)]
    job_path = _stage(tmp_path, tiny_model, "rm", "rm", recs)
    assert run(job_path) == 0
    # the scalar reward head is saved alongside the adapter
    assert (tmp_path / "rm" / "final" / "value_head.pt").exists()


def test_grpo_train_loop(tiny_model_dir):
    """GRPO's custom loop: generate rollouts, score them with a verifier, update (slow, CI)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from brewery_ai.train.grpo import grpo_train
    from brewery_ai.verifiers import FormatVerifier

    tok = AutoTokenizer.from_pretrained(str(tiny_model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir))
    prompts = [tok.encode("Say something.", add_special_tokens=False) for _ in range(3)]
    out = grpo_train(
        model, tok, prompts, FormatVerifier(regex=r"\S"),
        rollouts=2, max_samples=6, epochs=1.0, max_new_tokens=8, temperature=0.9,
    )
    assert out["samples"] == 6  # 3 prompts x 2 rollouts, within the max_samples cap


def test_embedding_contrastive_training(tmp_path, tiny_model):
    """P4.2: run_embedding_training end-to-end on the tiny Qwen3 backbone (slow, CI)."""
    import json

    from brewery_ai.train.embedding import run_embedding_training

    recs = [{"anchor": f"What is {i} plus {i}?", "positive": f"{2 * i}", "negative": f"unrelated fact {i}"} for i in range(16)]
    data = tmp_path / "triplets.jsonl"
    write_records(data, recs)
    out = tmp_path / "emb-adapter"
    result = run_embedding_training(str(tiny_model.id), str(data), str(out), epochs=2, batch_size=4, lr=1e-3, max_len=64, device="cpu")
    assert result["samples"] == 16 and result["steps"] == 8  # 16 records x 2 epochs / batch of 4
    assert (out / "adapter_config.json").exists() and (out / "adapter_model.safetensors").exists()
    assert (out / "tokenizer.json").exists()  # stage chaining resolves the tokenizer from final/
    assert all(isinstance(x, float) and x == x for x in result["loss"])  # finite losses
    cfg = json.loads((out / "embedding_config.json").read_text())
    assert cfg["pooling"] == "last" and cfg["target_modules"] and cfg["samples"] == 16


def test_embedding_resume_restores_cursor_and_training_state(tmp_path, tiny_model):
    from brewery_ai.train.embedding import run_embedding_training

    recs = [{"anchor": f"anchor {i}", "positive": f"positive {i}", "negative": f"negative {i}"} for i in range(8)]
    data = tmp_path / "resume-triplets.jsonl"
    write_records(data, recs)
    run_dir = tmp_path / "embedding-run"
    calls = {"n": 0}

    def stop_after_two():
        calls["n"] += 1
        return calls["n"] > 2

    first = run_embedding_training(
        str(tiny_model.id), str(data), str(tmp_path / "embedding-first"), epochs=2,
        batch_size=4, lr=1e-3, max_len=32, device="cpu", max_steps=4,
        run_dir=run_dir, save_steps=1, should_stop=stop_after_two,
    )
    assert first["steps"] == 2 and first["stopped"] is True
    ckpt = run_dir / "checkpoints" / "checkpoint-2"
    for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        assert (ckpt / name).is_file()

    resumed = run_embedding_training(
        str(tiny_model.id), str(data), str(tmp_path / "embedding-resumed"), epochs=2,
        batch_size=4, lr=1e-3, max_len=32, device="cpu", max_steps=4,
        run_dir=run_dir, start_step=2, resume_from=ckpt, save_steps=10_000,
    )
    assert resumed["steps"] == 2
    assert resumed["stopped"] is False
    with pytest.raises(ValueError, match="run configuration"):
        run_embedding_training(
            str(tiny_model.id), str(data), str(tmp_path / "embedding-mismatch"), epochs=2,
            batch_size=4, lr=1e-3, max_len=32, device="cpu", max_steps=6,
            run_dir=run_dir, start_step=2, resume_from=ckpt,
        )



def test_grpo_train_stops_when_asked(tiny_model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from brewery_ai.train.grpo import grpo_train
    from brewery_ai.verifiers import FormatVerifier

    tok = AutoTokenizer.from_pretrained(str(tiny_model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir))
    prompts = [tok.encode("Say something.", add_special_tokens=False) for _ in range(3)]
    out = grpo_train(model, tok, prompts, FormatVerifier(regex=r"\S"), rollouts=2, max_samples=6, max_new_tokens=4, should_stop=lambda: True)
    assert out["samples"] == 0 and out["stopped"] is True  # a stop request ends the loop without generating


def test_grpo_full_model_resume_and_retention(tiny_model_dir, tmp_path):
    """A full-model GRPO checkpoint restores weights and exact optimizer/sampler state."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from brewery_ai.train.grpo import grpo_train
    from brewery_ai.verifiers import FormatVerifier

    tok = AutoTokenizer.from_pretrained(str(tiny_model_dir))
    prompts = [tok.encode("Say something.", add_special_tokens=False) for _ in range(3)]
    run_dir = tmp_path / "grpo-resume"

    def make_model():
        return AutoModelForCausalLM.from_pretrained(str(tiny_model_dir))

    first = grpo_train(
        make_model(), tok, prompts, FormatVerifier(regex=r"\S"), rollouts=2,
        max_samples=6, epochs=1.0, max_new_tokens=4, run_dir=run_dir,
        save_steps=1, save_total_limit=2,
    )
    assert first["samples"] == 6
    checkpoints = run_dir / "checkpoints"
    assert not (checkpoints / "checkpoint-1").exists()
    assert (checkpoints / "checkpoint-2").is_dir()
    assert (checkpoints / "checkpoint-3").is_dir()
    for name in ("model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"):
        assert (checkpoints / "checkpoint-2" / name).is_file()
    state = json.loads((checkpoints / "checkpoint-2" / "trainer_state.json").read_text(encoding="utf-8"))
    assert state["sampler"]["cursor"] == {"epoch": 0, "prompt_index": 2}
    assert state["run_config"]["planned_steps"] == 3

    resumed = grpo_train(
        make_model(), tok, prompts, FormatVerifier(regex=r"\S"), rollouts=2,
        max_samples=6, epochs=1.0, max_new_tokens=4, run_dir=run_dir,
        save_steps=10_000, start_step=2, resume_checkpoint=checkpoints / "checkpoint-2",
    )
    assert resumed["samples"] == 6
    assert len(resumed["steps"]) == 1
    assert resumed["steps"][0]["step"] == 3
    with pytest.raises(ValueError, match="run configuration"):
        grpo_train(
            make_model(), tok, prompts, FormatVerifier(regex=r"\S"), rollouts=2,
            max_samples=6, epochs=2.0, max_new_tokens=4, run_dir=run_dir,
            save_steps=10_000, start_step=2, resume_checkpoint=checkpoints / "checkpoint-2",
        )


def test_embedding_visit_budget_never_overshoots_and_stops_when_asked(tmp_path, tiny_model):
    from brewery_ai.train.embedding import run_embedding_training

    recs = [{"anchor": f"What is {i} plus {i}?", "positive": f"{2 * i}", "negative": f"unrelated fact {i}"} for i in range(8)]
    data = tmp_path / "triplets8.jsonl"
    write_records(data, recs)
    out = tmp_path / "emb-adapter-8"
    # 10 planned visits with batch 4: two whole batches (8 samples), never a 12-sample overshoot
    result = run_embedding_training(str(tiny_model.id), str(data), str(out), epochs=10 / 8, batch_size=4, lr=1e-3, max_len=32, device="cpu")
    assert result["steps"] == 2 and result["stopped"] is False
    stopped = run_embedding_training(str(tiny_model.id), str(data), str(out), epochs=2, batch_size=4, lr=1e-3, max_len=32, device="cpu", should_stop=lambda: True)
    assert stopped["stopped"] is True and stopped["steps"] == 0
