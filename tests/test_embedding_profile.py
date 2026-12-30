"""P4.2 / P4.3: embedding-trainer pooling + the new model profiles (embedding, SDXL).

``pool_embeddings`` is pure torch (tested); the full training loop is exercised by the slow CPU
test in ``test_rl_train.py`` (and a real-weights GPU run). The profiles must load + lint clean
like every shipped profile.
"""

from __future__ import annotations

import pytest
import torch

from brewery_ai.train.embedding import pool_embeddings, run_embedding_training

_H = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], [[4.0, 4.0], [5.0, 5.0], [6.0, 6.0]]])
_MASK = torch.tensor([[1, 1, 1], [1, 1, 0]])  # second sequence has two real tokens


def test_pool_mean_averages_real_tokens():
    mean = pool_embeddings(_H, _MASK, "mean")
    assert mean.shape == (2, 2)
    assert torch.allclose(mean[0], torch.tensor([2.0, 2.0]))  # (1+2+3)/3
    assert torch.allclose(mean[1], torch.tensor([4.5, 4.5]))  # (4+5)/2, masked token excluded


def test_pool_last_takes_final_real_token():
    last = pool_embeddings(_H, _MASK, "last")
    assert torch.allclose(last[0], torch.tensor([3.0, 3.0]))
    assert torch.allclose(last[1], torch.tensor([5.0, 5.0]))  # index 1, not the padded index 2


def test_pool_rejects_bad_input():
    with pytest.raises(ValueError):
        pool_embeddings(_H, _MASK, "bogus")
    with pytest.raises(ValueError):
        pool_embeddings(torch.tensor([1.0, 2.0]), _MASK, "mean")  # not 3-D


def test_run_embedding_training_rejects_non_embedding_dataset(tmp_path):
    from brewery_ai.etf.io import write_records

    data = tmp_path / "traces.jsonl"
    write_records(data, [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}])
    with pytest.raises(ValueError, match="embedding"):
        run_embedding_training("m", str(data), str(tmp_path / "out"))


def test_embedding_and_sdxl_profiles_load_and_lint():
    from brewery_ai import model_profiles as MP
    from brewery_ai.models import registry

    registry.load_profiles.cache_clear()
    try:
        emb = registry.find_model("Qwen/Qwen3-Embedding-0.6B")
        assert emb is not None and emb.modality == "embedding" and emb.variant.kind == "embedding"
        sdxl = registry.find_model("stabilityai/stable-diffusion-xl-base-1.0")
        assert sdxl is not None and sdxl.modality == "image" and sdxl.variant.kind == "image"
        assert all(r["ok"] for r in MP.lint_profiles())  # the new profiles lint clean too
    finally:
        registry.load_profiles.cache_clear()