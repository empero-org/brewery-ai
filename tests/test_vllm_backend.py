"""vLLM backend: sampling translation, batched generation with LoRA, speculative config and fallbacks."""

import sys
import types
from pathlib import Path

from brewery_ai.train import vllm_backend
from brewery_ai.train.infer import _generate_vllm


def test_vllm_is_not_installed_here():
    assert vllm_backend.vllm_available() is False
    assert vllm_backend.generate_batch("m", ["p"]) is None


def test_generate_returns_none_without_vllm():
    assert _generate_vllm(Path("missing"), [], system=None, compare_base=False, max_new_tokens=8, thinking=False) is None


def test_sampling_kwargs_only_keeps_known_keys():
    assert vllm_backend.sampling_kwargs({"temperature": 0.7, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.1, "min_p": 0.05, "max_new_tokens": 10}) == {"temperature": 0.7, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.1, "min_p": 0.05}


def _fake_vllm(monkeypatch, calls):
    class SamplingParams:
        def __init__(self, **kw):
            calls.setdefault("params", []).append(kw)

    class LoRARequest:
        def __init__(self, name, lora_id, path):
            calls["lora"] = (name, lora_id, path)

    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = SamplingParams
    req = types.ModuleType("vllm.lora.request")
    req.LoRARequest = LoRARequest
    lora = types.ModuleType("vllm.lora")
    lora.request = req
    vllm.lora = lora
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", req)
    return vllm


def test_generate_batch_batches_prompts_with_lora_and_sampling(monkeypatch):
    calls = {}
    _fake_vllm(monkeypatch, calls)

    class Out:
        def __init__(self, text):
            self.text = text

    class Result:
        def __init__(self, text):
            self.outputs = [Out(text)]

    class FakeLLM:
        def generate(self, prompts, params, **kw):
            calls["prompts"] = prompts
            calls["gen_kw"] = kw
            return [Result("  answer one  "), Result("answer two")]

    out = vllm_backend.generate_batch("m", ["p1", "p2"], adapter_path="/a", sampling={"temperature": 0.5}, max_new_tokens=[10, 20], stop_token_ids=[1], llm=FakeLLM())
    assert out == ["answer one", "answer two"]
    assert calls["prompts"] == ["p1", "p2"]
    assert calls["params"][0]["max_tokens"] == 10 and calls["params"][1]["max_tokens"] == 20
    assert calls["params"][0]["temperature"] == 0.5 and calls["params"][0]["stop_token_ids"] == [1]
    assert calls["lora"] == ("brewery", 1, "/a") and "lora_request" in calls["gen_kw"]


def test_make_llm_enables_lora_and_speculative_decoding(monkeypatch):
    calls = {}
    vllm = _fake_vllm(monkeypatch, calls)

    class FakeLLM:
        def __init__(self, **kw):
            calls["llm"] = kw

    vllm.LLM = FakeLLM
    vllm_backend.make_llm("base", adapter_path="/adapter", max_lora_rank=32, speculative_model="draft")
    assert calls["llm"]["enable_lora"] is True
    assert calls["llm"]["max_lora_rank"] == 32 and calls["llm"]["max_loras"] == 1
    assert calls["llm"]["speculative_config"] == {"model": "draft", "num_speculative_tokens": 5}
    assert calls["llm"]["gpu_memory_utilization"] == 0.85

    monkeypatch.setenv("BREWERY_VLLM_GPU_MEMORY_UTILIZATION", "0.7")
    vllm_backend.make_llm("base")
    assert calls["llm"]["gpu_memory_utilization"] == 0.7
    assert "trust_remote_code" not in calls["llm"]

    vllm_backend.make_llm("base", trust_remote_code=True)
    assert calls["llm"]["trust_remote_code"] is True
