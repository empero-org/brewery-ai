"""Property-based checks for ETF normalization and JSONL round-trips."""

from __future__ import annotations

import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from brewery_ai.etf.io import read_records, write_records
from brewery_ai.etf.schema import normalize_record

text = st.text(min_size=1, max_size=80, alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00")).filter(lambda s: s.strip())  # type: ignore[arg-type]
role = st.sampled_from(["user", "assistant"])


def _trace(messages):
    return {"messages": [{"role": r, "content": c} for r, c in messages]}


@settings(max_examples=50, deadline=None)
@given(text)
def test_text_record_normalizes_idempotently(value):
    record, issues = normalize_record({"text": value})
    assert record is not None and not [i for i in issues if i.level == "error"]
    again, again_issues = normalize_record(record)
    assert again == record and not [i for i in again_issues if i.level == "error"]


@settings(max_examples=50, deadline=None)
@given(st.lists(st.tuples(role, text), min_size=1, max_size=5))
def test_trace_record_normalizes_idempotently(messages):
    record, issues = normalize_record(_trace([("user", "hi")] + list(messages) + [("assistant", "ok")]))
    assert record is not None and not [i for i in issues if i.level == "error"]
    again, again_issues = normalize_record(record)
    assert again == record and not [i for i in again_issues if i.level == "error"]


@settings(max_examples=40, deadline=None)
@given(text, text, text)
def test_embedding_record_normalizes_idempotently(anchor, positive, negative):
    record, issues = normalize_record({"anchor": anchor, "positive": positive, "negative": negative})
    assert record is not None and not [i for i in issues if i.level == "error"]
    again, again_issues = normalize_record(record)
    assert again == record and not [i for i in again_issues if i.level == "error"]


@settings(max_examples=30, deadline=None)
@given(st.lists(text, min_size=1, max_size=5), st.lists(text, min_size=1, max_size=5))
def test_write_read_round_trip_preserves_records(texts, completions):
    n = min(len(texts), len(completions))
    records = []
    for t, c in zip(texts[:n], completions[:n], strict=False):
        rec, _ = normalize_record({"prompt": t, "completion": c})
        if rec is not None:
            records.append(rec)
    if not records:
        return
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "data.jsonl"
        written = write_records(path, records)
        assert written == len(records)
        assert read_records(path) == records
