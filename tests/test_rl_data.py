"""P3: data encoding for the new objectives (orpo/rm pairs, kto labelled, grpo prompts).

Encoding-only (no training), so these run fast where the Qwen3 tokenizer is available.
"""

from __future__ import annotations

import json

import pytest

from brewery_ai.etf.io import write_records
from brewery_ai.etf.render import IGNORE_INDEX
from brewery_ai.models.registry import get_model
from brewery_ai.train.data import build_samples, chat_format_for


@pytest.fixture(scope="module")
def fmt():
    return chat_format_for(get_model("Qwen/Qwen3-0.6B"))


def _pairs():
    return [{"messages": [{"role": "user", "content": "q"}], "chosen": "good answer", "rejected": "bad answer"} for _ in range(4)]


@pytest.mark.parametrize("objective", ["orpo", "rm"])
def test_orpo_rm_reuse_preference_pairs(tmp_path, fmt, qwen_tokenizer, objective):
    p = tmp_path / "d.jsonl"
    write_records(p, _pairs())
    items, counts = build_samples(p, qwen_tokenizer, fmt, max_len=256, objective=objective)
    assert counts["pairs"] == 4
    assert all(hasattr(it, "chosen_ids") and hasattr(it, "rejected_ids") for it in items)


def test_kto_labelled_samples(tmp_path, fmt, qwen_tokenizer):
    recs = [
        {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}], "label": True},
        {"messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}], "label": False},
    ]
    p = tmp_path / "d.jsonl"
    write_records(p, recs)
    items, counts = build_samples(p, qwen_tokenizer, fmt, max_len=256, objective="kto")
    assert counts["samples"] == 2 and counts["good"] == 1
    assert all(isinstance(it, tuple) and len(it) == 2 for it in items)
    samples, labels = zip(*items, strict=True)
    assert all(hasattr(s, "input_ids") and s.num_trainable > 0 for s in samples)
    assert sorted(labels) == [False, True]


def test_kto_numeric_labels_keep_their_meaning(tmp_path, fmt, qwen_tokenizer):
    # A 0.0 label used to be dropped on load and the answer then counted as desirable.
    recs = [
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": f"a{i}"}], "label": label}
        for i, label in enumerate([1.0, 0.0, 1, 0])
    ]
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    items, counts = build_samples(p, qwen_tokenizer, fmt, max_len=256, objective="kto")
    assert counts["samples"] == 4 and counts["good"] == 2
    assert sorted(label for _, label in items) == [False, False, True, True]


def test_kto_skips_records_without_a_usable_label(tmp_path, fmt, qwen_tokenizer):
    turns = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    recs = [{"messages": turns, "label": False}, {"messages": turns}, {"messages": turns, "label": "bad"}, {"messages": turns, "label": -1}]
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    items, counts = build_samples(p, qwen_tokenizer, fmt, max_len=256, objective="kto")
    assert [label for _, label in items] == [False]
    assert counts["good"] == 0 and counts["skipped_unlabelled"] == 3


def test_grpo_prompt_only(tmp_path, fmt, qwen_tokenizer):
    # valid ETF records (user+assistant); GRPO keeps only the prompt and lets the model generate
    recs = [{"messages": [{"role": "user", "content": f"tell me joke {i}"}, {"role": "assistant", "content": "ignored"}]} for i in range(3)]
    p = tmp_path / "d.jsonl"
    write_records(p, recs)
    items, counts = build_samples(p, qwen_tokenizer, fmt, max_len=256, objective="grpo")
    assert counts["samples"] == 3
    assert all(len(it.labels) == len(it.input_ids) for it in items)
    assert all(all(x == IGNORE_INDEX for x in it.labels) for it in items)  # no supervised tokens