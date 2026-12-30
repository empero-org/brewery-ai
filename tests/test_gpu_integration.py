"""Real-GPU integration tests for paths that are only mocked in the fast suite.

Run with ``pytest -m gpu`` on a CUDA/ROCm machine. These tests skip cleanly when no GPU is
available, so the normal CPU CI job can still collect them without failing.
"""

from __future__ import annotations

import json
import shutil

import pytest

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.slow, pytest.mark.gpu]


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm GPU")


def test_gpu_qlora_training_and_eval_roundtrip(tmp_path, tiny_model):
    _require_cuda()
    pytest.importorskip("bitsandbytes")
    import yaml

    from brewery_ai.etf.io import write_records
    from brewery_ai.train.config import build_job
    from brewery_ai.train.eval import run_eval
    from brewery_ai.train.runner import run

    run_dir = tmp_path / "qlora-run"
    records = [
        {"messages": [{"role": "user", "content": f"Say hi {i}"}, {"role": "assistant", "content": f"hi {i}"}]}
        for i in range(4)
    ]
    write_records(run_dir / "data/train.jsonl", records)
    job, report = build_job(
        model=tiny_model, project="gpu-qlora", method="qlora", objective="sft",
        train_path="data/train.jsonl", eval_path=None, num_train=len(records), bf16=True,
        vram_gb=16.0,
        overrides={
            "max_seq_len": 64, "effective_batch": 2, "micro_batch_size": 1,
            "optimizer": "adamw_torch", "epochs": 1, "max_steps": 2,
            "gradient_checkpointing": False,
        },
        expert_override=True,
    )
    assert not report["errors"], report
    job.job_id = "gpu-qlora"
    job.runtime.save_steps = 10_000
    job_path = job.save(run_dir / "job.yaml")
    assert run(job_path) == 0, (run_dir / "status.json").read_text()
    assert (run_dir / "final/adapter_model.safetensors").is_file()

    suite = run_dir / "suite.yaml"
    suite.write_text(
        yaml.safe_dump({"name": "gpu-qlora-eval", "defaults": {"max_new_tokens": 4}, "items": [
            {"prompt": "Say hi", "expect": {"min_words": 0}},
        ]}),
        encoding="utf-8",
    )
    summary = run_eval(run_dir, suite, "eval.jsonl", "eval_summary.json", threshold=0.0)
    assert summary["n"] == 1 and summary["gate"] is True
    assert (run_dir / "eval.jsonl").is_file()


def test_gpu_embedding_init_from_merges_and_continues(tmp_path, tiny_model_dir, qwen_tokenizer):
    _require_cuda()
    from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

    from brewery_ai.etf.io import write_records
    from brewery_ai.models.registry import from_snapshot, get_model, snapshot
    from brewery_ai.train.config import build_job
    from brewery_ai.train.runner import run

    embedding_dir = tmp_path / "tiny-embedding"
    cfg = Qwen3Config(
        vocab_size=len(qwen_tokenizer), hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=2048, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    Qwen3Model(cfg).save_pretrained(embedding_dir)
    AutoTokenizer.from_pretrained(tiny_model_dir).save_pretrained(embedding_dir)

    snap = snapshot(get_model("Qwen/Qwen3-Embedding-0.6B"))
    snap["variants"][0].update(
        id=str(embedding_dir), label="tiny-embedding", params_b=0.01,
        layers=2, hidden=64, intermediate=128, heads=4, kv_heads=2, head_dim=16,
    )
    model = from_snapshot(snap)
    records = [{"anchor": f"question {i}", "positive": f"answer {i}", "negative": f"other {i}"} for i in range(4)]

    stage1 = tmp_path / "embed-stage-1"
    write_records(stage1 / "data/train.jsonl", records)
    job1, report1 = build_job(
        model=model, project="gpu-embedding", method="lora", objective="sft",
        train_path="data/train.jsonl", eval_path=None, num_train=len(records), bf16=False,
        vram_gb=16.0,
        overrides={"max_seq_len": 64, "effective_batch": 2, "micro_batch_size": 1, "epochs": 1, "max_steps": 1},
        expert_override=True,
    )
    assert not report1["errors"], report1
    job1.job_id = "embed-stage-1"
    job1.runtime.save_steps = 10_000
    assert run(job1.save(stage1 / "job.yaml")) == 0, (stage1 / "status.json").read_text()

    stage2 = tmp_path / "embed-stage-2"
    write_records(stage2 / "data/train.jsonl", records)
    job2, report2 = build_job(
        model=model, project="gpu-embedding", method="lora", objective="sft",
        init_from={"job_id": "embed-stage-1"}, train_path="data/train.jsonl", eval_path=None,
        num_train=len(records), bf16=False, vram_gb=16.0,
        overrides={"max_seq_len": 64, "effective_batch": 2, "micro_batch_size": 1, "epochs": 1, "max_steps": 1},
        expert_override=True,
    )
    assert not report2["errors"], report2
    job2.job_id = "embed-stage-2"
    job2.runtime.save_steps = 10_000
    assert run(job2.save(stage2 / "job.yaml")) == 0, (stage2 / "status.json").read_text()
    assert (stage1 / "merged/config.json").is_file()
    assert (stage1 / "merged/tokenizer.json").is_file()
    assert (stage2 / "final/adapter_model.safetensors").is_file()


def test_gpu_image_lora_resume_restores_checkpoint(tmp_path, monkeypatch):
    _require_cuda()
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    from diffusers import UNet2DConditionModel
    from PIL import Image

    from brewery_ai.etf.io import write_records
    from brewery_ai.models.registry import from_snapshot, get_model, snapshot
    from brewery_ai.train import image as timage
    from brewery_ai.train.config import build_job
    from brewery_ai.train.status import StatusWriter

    model_dir = tmp_path / "tiny-sdxl"
    unet = UNet2DConditionModel(
        sample_size=64, in_channels=4, out_channels=4, cross_attention_dim=32,
        block_out_channels=[32, 64, 128, 128], attention_head_dim=4, layers_per_block=1,
        addition_embed_type="text_time", addition_time_embed_dim=8,
        projection_class_embeddings_input_dim=6 * 8 + 32,
    )
    unet.save_pretrained(model_dir / "unet")

    run_dir = tmp_path / "image-run"
    (run_dir / "data/images").mkdir(parents=True)
    Image.new("RGB", (64, 64), "red").save(run_dir / "data/images/photo.png")
    write_records(run_dir / "data/images/train.jsonl", [{"image": "photo.png", "caption": "a red square"}])

    snap = snapshot(get_model("stabilityai/stable-diffusion-xl-base-1.0"))
    snap["variants"][0].update(
        id=str(model_dir), label="tiny-sdxl", params_b=0.01,
        text_encoder_params_b=0.001, vae_params_b=0.001,
    )
    model = from_snapshot(snap)
    job, report = build_job(
        model=model, project="gpu-image", method="lora", objective="sft",
        train_path="data/images/train.jsonl", eval_path=None, num_train=1, bf16=True,
        vram_gb=80.0,
        overrides={
            "resolution": 512, "max_steps": 2, "save_steps": 1,
            "micro_batch_size": 1, "grad_accum": 1, "learning_rate": 1e-3,
            "lora_rank": 4, "lora_targets": ["to_q"], "sample_every": 0,
            "optimizer": "adamw_torch", "gradient_checkpointing": False, "precision": "fp32",
        },
        expert_override=True,
    )
    assert not report["errors"], report
    job.job_id = "gpu-image"
    job.runtime.save_steps = 1

    pe = torch.randn(77, 32)
    pooled = torch.randn(32)
    cache = {
        "captions": [["a red square"]],
        "embeds": {"": (pe, pooled), "a red square": (pe, pooled)},
        "embeds_by_item": None,
        "latents": [{"mean": torch.randn(4, 8, 8), "std": torch.ones(4, 8, 8), "bucket": (64, 64)}],
        "latents_mean": torch.zeros(1, 4, 1, 1),
        "latents_inv_std": torch.ones(1, 4, 1, 1),
        "time_ids": {(64, 64): torch.tensor(timage.sdxl_time_ids(64, 64))},
    }
    monkeypatch.setattr(timage, "cache_features", lambda *a, **k: cache)
    monkeypatch.setattr(timage, "preview_prompts", lambda *a, **k: [])

    first = timage.run_image(job, run_dir, StatusWriter(run_dir), resume=False)
    assert first["metrics"]["steps"] == 2
    ckpt = run_dir / "checkpoints/checkpoint-1"
    for name in ("pytorch_lora_weights.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"):
        assert (ckpt / name).is_file(), name

    resumed = timage.run_image(job, run_dir, StatusWriter(run_dir), resume=True)
    assert resumed["metrics"]["steps"] == 2
    assert (run_dir / "final/pytorch_lora_weights.safetensors").is_file()


def test_gpu_vllm_eval_serves_the_full_model(tmp_path, tiny_model, tiny_model_dir, monkeypatch):
    _require_cuda()
    pytest.importorskip("vllm")
    import yaml

    from brewery_ai.train.config import build_job
    from brewery_ai.train.eval import run_eval

    run_dir = tmp_path / "vllm-eval"
    (run_dir / "data").mkdir(parents=True)
    (run_dir / "data/train.jsonl").write_text("", encoding="utf-8")
    job, report = build_job(
        model=tiny_model, project="gpu-vllm", method="full", objective="sft",
        train_path="data/train.jsonl", eval_path=None, num_train=1, bf16=True,
        vram_gb=16.0,
        overrides={"max_seq_len": 64, "effective_batch": 1, "micro_batch_size": 1,
                   "optimizer": "adamw_torch", "epochs": 1},
        expert_override=True,
    )
    assert not report["errors"], report
    job.job_id = "gpu-vllm"
    job.save(run_dir / "job.yaml")
    shutil.copytree(tiny_model_dir, run_dir / "final")

    suite = run_dir / "suite.yaml"
    suite.write_text(
        yaml.safe_dump({"name": "gpu-vllm-eval", "defaults": {"max_new_tokens": 4}, "items": [
            {"prompt": "Say hi", "expect": {"min_words": 0}},
        ]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("BREWERY_VLLM", "1")
    summary = run_eval(run_dir, suite, "eval.jsonl", "eval_summary.json", threshold=0.0)
    assert summary["n"] == 1 and summary["gate"] is True
    rows = [json.loads(line) for line in (run_dir / "eval.jsonl").read_text().splitlines() if line.strip()]
    assert rows and rows[0].get("finish_reason") in {"stop", "length", "eos"}
