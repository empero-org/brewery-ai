"""Render cache, warmup guard and GPU power-state parsing."""

import json

import pytest

from brewery_ai.etf.render import ChatFormat
from brewery_ai.hardware.probe import parse_power_csv
from brewery_ai.models.registry import get_model
from brewery_ai.train import data as tdata


@pytest.fixture
def fmt():
    m = get_model("Qwen/Qwen3-0.6B")
    return ChatFormat.from_dict(m.chat_format_dict())


def write_etf(path, answer="hi there"):
    rec = {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": answer}]}
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")


def test_render_cache_miss_then_hit(tmp_path, qwen_tokenizer, fmt):
    src = tmp_path / "d.jsonl"
    write_etf(src)
    samples, counts, cached = tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    assert samples and not cached
    assert (tmp_path / "d.jsonl.cache.pkl").exists()
    assert (tmp_path / "d.jsonl.cache.json").exists()
    samples2, counts2, cached2 = tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    assert cached2
    assert len(samples2) == len(samples)
    assert counts2 == counts


def test_render_cache_invalidated_by_same_size_same_mtime_edit(tmp_path, qwen_tokenizer, fmt):
    import os

    src = tmp_path / "d.jsonl"
    write_etf(src, answer="hi there")
    tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    st = src.stat()
    # same length, different content, timestamps restored (like cp -p or rsync -t)
    write_etf(src, answer="yo there")
    assert src.stat().st_size == st.st_size
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns))
    _, _, cached = tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    assert not cached


def test_render_cache_invalidated_by_tokenizer_template_change(tmp_path, qwen_tokenizer, fmt):
    src = tmp_path / "d.jsonl"
    write_etf(src)
    tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    original = qwen_tokenizer.chat_template
    try:
        qwen_tokenizer.chat_template = "{{ messages }}"
        _, _, cached = tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
        assert not cached
    finally:
        qwen_tokenizer.chat_template = original


def test_render_cache_force_bypasses(tmp_path, qwen_tokenizer, fmt):
    src = tmp_path / "d.jsonl"
    write_etf(src)
    tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    _, _, cached = tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft", force=True)
    assert not cached


def test_render_cache_invalidated_by_source_change(tmp_path, qwen_tokenizer, fmt):
    src = tmp_path / "d.jsonl"
    write_etf(src)
    tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    write_etf(src, answer="a much longer answer that changes the file size")
    _, _, cached = tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    assert not cached


def test_render_cache_invalidated_by_param_change(tmp_path, qwen_tokenizer, fmt):
    src = tmp_path / "d.jsonl"
    write_etf(src)
    tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    _, _, cached = tdata.render_cached(src, qwen_tokenizer, fmt, 64, "drop", 42, "sft")
    assert not cached


def test_render_cache_corrupt_meta_falls_back(tmp_path, qwen_tokenizer, fmt):
    src = tmp_path / "d.jsonl"
    write_etf(src)
    tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    (tmp_path / "d.jsonl.cache.json").write_text("{not json", encoding="utf-8")
    samples, _, cached = tdata.render_cached(src, qwen_tokenizer, fmt, 128, "drop", 42, "sft")
    assert samples and not cached


def test_warmup_guard_raises_tiny_warmups(tmp_path):
    from brewery_ai.train.config import build_job
    from brewery_ai.train.runner import training_arguments

    m = get_model("Qwen/Qwen3-0.6B")
    job, report = build_job(
        model=m,
        project="t",
        method="lora",
        objective="sft",
        train_path=str(tmp_path / "d.jsonl"),
        eval_path=None,
        num_train=100,
        vram_gb=12,
        bf16=True,
        overrides={"max_steps": 20, "warmup_ratio": 0.05},
    )
    assert not report["errors"]
    kw = training_arguments(job, tmp_path, "bf16", 100, False)
    warm = getattr(kw, "warmup_steps", 0) or getattr(kw, "warmup_ratio", 0)
    assert warm == pytest.approx(3 / 20)


def test_parse_power_csv_flags_power_cap():
    rows = parse_power_csv("0, 72, 94.16, 140.00, 0x0000000000000004\n")
    assert rows[0]["throttle"] == 4
    assert "power cap" in rows[0]["throttle_names"]
    assert rows[0]["temp_c"] == "72"


def test_parse_power_csv_flags_thermal():
    rows = parse_power_csv("0, 88, 120.0, 140.0, 0x0000000000000010\n")
    assert "hardware thermal" in rows[0]["throttle_names"]


def test_parse_power_csv_idle_and_empty():
    assert parse_power_csv("") == []
    rows = parse_power_csv("0, 50, 10.0, 140.0, 0x0000000000000001\n")
    assert rows[0]["throttle_names"] == ["idle"]