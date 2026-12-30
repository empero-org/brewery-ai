"""An empty adapter must be detected, and a compiled save must produce a real one."""

import tempfile
from pathlib import Path

import pytest

from brewery_ai.train.runner import adapter_is_empty


def _write(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


def test_empty_adapter_header_is_detected():
    d = Path(tempfile.mkdtemp())
    # exactly what a compiled save wrote: a safetensors header with no tensors
    f = _write(d / "adapter_model.safetensors", b' \x00\x00\x00\x00\x00\x00\x00{"__metadata__":{"format":"pt"}}')
    assert adapter_is_empty(f)


def test_real_adapter_is_not_empty():
    d = Path(tempfile.mkdtemp())
    f = _write(d / "adapter_model.safetensors", b"x" * 1_843_296)
    assert not adapter_is_empty(f)


def test_missing_adapter_is_not_reported_empty():
    # a full fine-tune has no adapter file at all; that is not an error
    assert not adapter_is_empty(Path(tempfile.mkdtemp()) / "adapter_model.safetensors")


def test_threshold_boundary():
    d = Path(tempfile.mkdtemp())
    assert adapter_is_empty(_write(d / "a", b"x" * 64))
    assert not adapter_is_empty(_write(d / "b", b"x" * 65))


def test_compiled_save_writes_tensors():
    """The regression itself: a compiled model must not save an empty adapter."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        "hf-internal-testing/tiny-random-gpt2", dtype=torch.float32
    )
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"]))
    compiled = torch.compile(model)

    d = Path(tempfile.mkdtemp())
    # mirror trainer.py:4000-4004, which is what the bug hinged on
    state_dict = {k.removeprefix("_orig_mod."): v for k, v in compiled.state_dict().items()}
    model.save_pretrained(str(d), state_dict=state_dict)

    assert not adapter_is_empty(d / "adapter_model.safetensors")