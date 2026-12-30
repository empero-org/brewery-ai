"""P4.4: collect_items wires ETF image_edit records (source+instruction -> target) into image training.

No torch/diffusers needed - collect_items is pure path/record logic (image.py imports torch lazily).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("PIL", reason="pillow builds the test images")
from PIL import Image  # noqa: E402

from brewery_ai.etf.io import write_records  # noqa: E402
from brewery_ai.train.image import collect_items  # noqa: E402


def _png(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)


def _job(rel: str = "data/train.jsonl"):
    return SimpleNamespace(data=SimpleNamespace(train=rel))


def test_collect_items_wires_image_edit_pairs(tmp_path):
    run = tmp_path / "run"
    data = run / "data"
    _png(data / "photo.png", (0, 255, 0))
    _png(data / "before.png", (255, 0, 0))
    _png(data / "after.png", (0, 0, 255))
    write_records(
        data / "train.jsonl",
        [
            {"image": "photo.png", "caption": "a photo of sks corgi"},
            {"source_image": "before.png", "instruction": "make it snowy", "target_image": "after.png", "repeat": 2},
            {"source_image": "before.png", "instruction": "remove the hat"},  # no target -> skipped
        ],
    )
    items = collect_items(_job(), run)
    assert len(items) == 3  # 1 photo + 2 repeats of the edit pair
    photo = items[0]
    assert photo["path"].name == "photo.png" and photo["captions"] == ["a photo of sks corgi"]
    assert "source" not in photo  # plain image records keep their original shape
    edits = [it for it in items if it.get("source") is not None]
    assert len(edits) == 2
    for it in edits:
        assert it["path"].name == "after.png"  # the target is what the flow-matching loop learns
        assert it["source"].name == "before.png"
        assert it["captions"] == ["make it snowy"]  # the instruction conditions generation
        assert it["instruction"] == "make it snowy"


def test_collect_items_error_counts_targetless_edits(tmp_path):
    run = tmp_path / "run"
    data = run / "data"
    _png(data / "before.png", (255, 0, 0))
    write_records(data / "train.jsonl", [{"source_image": "before.png", "instruction": "x"}])
    with pytest.raises(RuntimeError, match="image_edit"):
        collect_items(_job(), run)


def test_collect_items_accepts_absolute_paths(tmp_path):
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    _png(tmp_path / "elsewhere.png", (1, 2, 3))
    write_records(run / "data" / "train.jsonl", [{"image": str(tmp_path / "elsewhere.png"), "caption": "abs"}])
    items = collect_items(_job(), run)
    assert items[0]["path"] == tmp_path / "elsewhere.png"