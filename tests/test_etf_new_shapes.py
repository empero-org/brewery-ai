"""P4.2 / P4.4: the ETF 'embedding' and 'image_edit' record shapes.

These are the data-format deliverables; the encoder / image-edit *training* pipelines that
consume them are hardware-only. Additive to the schema, so
the existing trace/text/completion/image tests stay green.
"""

from __future__ import annotations

from brewery_ai.etf.io import read_records, write_records
from brewery_ai.etf.schema import detect_kind, ensure_record, normalize_record, record_fingerprint, record_kind


def test_detect_new_kinds_without_collision():
    assert detect_kind({"anchor": "q", "positive": "p"}) == "embedding"
    assert detect_kind({"source_image": "a.png", "instruction": "do"}) == "image_edit"
    # existing kinds still detect exactly as before
    assert detect_kind({"messages": []}) == "trace"
    assert detect_kind({"image": "a.png"}) == "image"
    assert detect_kind({"text": "x"}) == "text"
    assert detect_kind({"prompt": "p", "completion": "c"}) == "completion"
    # a record mixing an old and a new kind is ambiguous, not silently mis-kinded
    assert detect_kind({"image": "a.png", "source_image": "b.png"}) == "ambiguous"


def test_normalize_embedding():
    rec, issues = normalize_record({"anchor": " q ", "positive": " p ", "negative": " n "})
    assert rec == {"anchor": "q", "positive": "p", "negative": "n"}
    assert not any(i.level == "error" for i in issues)
    assert normalize_record({"anchor": "q", "positive": "p"})[0] == {"anchor": "q", "positive": "p"}  # negative optional
    assert normalize_record({"anchor": "", "positive": "p"})[0] is None  # empty anchor
    assert normalize_record({"anchor": "q", "positive": "  "})[0] is None  # blank positive


def test_normalize_image_edit():
    rec, issues = normalize_record({"source_image": " a.png ", "instruction": " make it snowy ", "target_image": " b.png "})
    assert rec == {"source_image": "a.png", "instruction": "make it snowy", "target_image": "b.png"}
    assert not any(i.level == "error" for i in issues)
    rec2, issues2 = normalize_record({"source_image": "a.png", "instruction": "do"})  # target optional -> warning
    assert rec2 == {"source_image": "a.png", "instruction": "do"}
    assert any(i.level == "warning" and i.code == "missing_target" for i in issues2)
    assert normalize_record({"instruction": "do"})[0] is None  # no source_image
    assert normalize_record({"source_image": "a.png"})[0] is None  # no instruction


def test_record_kind_and_fingerprint():
    emb = ensure_record({"anchor": "q", "positive": "p"})
    edit = ensure_record({"source_image": "a.png", "instruction": "do", "target_image": "b.png"})
    assert record_kind(emb) == "embedding" and record_kind(edit) == "image_edit"
    assert record_fingerprint(emb) == record_fingerprint({"anchor": "q", "positive": "p"})  # stable
    assert record_fingerprint(emb) != record_fingerprint({"anchor": "q", "positive": "r"})  # distinct
    assert record_fingerprint(edit) != record_fingerprint({"source_image": "a.png", "instruction": "no"})


def test_new_shapes_roundtrip_through_io(tmp_path):
    path = tmp_path / "d.jsonl"
    write_records(path, [
        ensure_record({"anchor": "q", "positive": "p", "negative": "n"}),
        ensure_record({"source_image": "a.png", "instruction": "do", "target_image": "b.png"}),
    ])
    rows = read_records(path)
    assert len(rows) == 2
    assert record_kind(rows[0]) == "embedding" and rows[0]["anchor"] == "q"
    assert record_kind(rows[1]) == "image_edit" and rows[1]["instruction"] == "do"