"""Audit fixes: structural config validation, atomic render cache, strict host keys, slug safety."""

import json

import pytest
from pydantic import ValidationError

from brewery_ai.project import slugify
from brewery_ai.remote.sshutil import SSHSpec
from brewery_ai.remote.target import SSHTarget
from brewery_ai.train import data as tdata  # type: ignore[attr-defined]
from brewery_ai.train.config import DataConfig, LoraSettings, OptimSettings, RuntimeSettings


# ---------------------------------------------------------------- H2: structural validation
@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 1e-4, "micro_batch_size": 0},
        {"learning_rate": 1e-4, "grad_accum": 0},
        {"learning_rate": 1e-4, "max_steps": 0},
        {"learning_rate": 0.0},
        {"learning_rate": 1e-4, "warmup_ratio": 1.5},
        {"learning_rate": 1e-4, "epochs": 0},
        {"learning_rate": 1e-4, "max_grad_norm": 0},
    ],
)
def test_optim_settings_reject_structural_nonsense(kwargs):
    with pytest.raises(ValidationError):
        OptimSettings(**kwargs)


def test_lora_and_data_and_runtime_constraints():
    with pytest.raises(ValidationError):
        LoraSettings(rank=0)
    with pytest.raises(ValidationError):
        LoraSettings(dropout=2.0)
    DataConfig(train="x", max_seq_len=0)  # legitimate for image jobs; text jobs are checked in validate_job
    with pytest.raises(ValidationError):
        DataConfig(train="x", max_seq_len=-1)
    with pytest.raises(ValidationError):
        RuntimeSettings(num_gpus=0)
    with pytest.raises(ValidationError):
        RuntimeSettings(save_steps=0)


def test_valid_settings_still_construct():
    OptimSettings(learning_rate=1e-4)
    LoraSettings()
    DataConfig(train="x")


# ---------------------------------------------------------------- M3: atomic cache write
def test_render_cache_leaves_no_temp_files(tmp_path, qwen_tokenizer):
    from brewery_ai.etf.render import ChatFormat
    from brewery_ai.models.registry import get_model

    fmt = ChatFormat.from_dict(get_model("Qwen/Qwen3-0.6B").chat_format_dict())
    src = tmp_path / "d.jsonl"
    src.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}) + "\n", encoding="utf-8")
    tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []
    assert (tmp_path / "d.jsonl.cache.pkl").exists()
    assert (tmp_path / "d.jsonl.cache.json").exists()


# ---------------------------------------------------------------- M1: strict host keys
def test_strict_host_key_option():
    loose = SSHTarget(SSHSpec(host="example.com"))._base()
    strict = SSHTarget(SSHSpec(host="example.com", strict_host_key=True))._base()
    assert "StrictHostKeyChecking=accept-new" in loose
    assert "StrictHostKeyChecking=yes" in strict


# ---------------------------------------------------------------- L2: slug safety
@pytest.mark.parametrize("name", ["..", ".", "../x", "a/b", "  ", "a..b"])
def test_slugify_never_yields_a_traversing_name(name):
    slug = slugify(name)
    assert slug and slug not in (".", "..")
    assert "/" not in slug
    assert "\\" not in slug