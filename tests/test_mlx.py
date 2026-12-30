"""P6.4: MLX backend guards + converters.

The LoRA training run itself needs Apple Silicon (mlx/mlx_lm), so it is verified on a Mac /
CI `slow` job; these tests cover the import guard, validation and the ETF->mlx converter,
which run anywhere.
"""

from __future__ import annotations

import json

import pytest

from brewery_ai.train import mlx  # type: ignore[attr-defined]


def test_mlx_available_reflects_import():
    assert mlx.mlx_available() is mlx.HAS_MLX


def test_validate_requires_mlx():
    if mlx.HAS_MLX:
        pytest.skip("mlx is installed (Apple Silicon)")
    with pytest.raises(RuntimeError):
        mlx.validate_mlx_request("apple/model-1b", rank=8)


def test_validate_rank_bounds(monkeypatch):
    monkeypatch.setattr(mlx, "HAS_MLX", True)
    with pytest.raises(ValueError):
        mlx.validate_mlx_request("m", rank=0)
    with pytest.raises(ValueError):
        mlx.validate_mlx_request("m", rank=999)
    mlx.validate_mlx_request("m", rank=8)  # a valid rank passes the guard


def test_chat_text_renders_messages():
    rec = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    assert mlx._chat_text(rec) == "user: hi\nassistant: hello"
    assert mlx._chat_text({"messages": [{"role": "user", "content": [{"text": "a"}, {"text": "b"}]}]}) == "user: a b"


def test_etf_to_mlx_writes_train_jsonl(tmp_path):
    data, etf = tmp_path / "data", tmp_path / "d.jsonl"
    etf.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) + "\n", encoding="utf-8")
    mlx._etf_to_mlx(etf, data)
    rec = json.loads((data / "train.jsonl").read_text(encoding="utf-8").strip())
    assert "user: q" in rec["text"] and "assistant: a" in rec["text"]