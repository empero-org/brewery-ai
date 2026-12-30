"""Optional vLLM backend: fast batched generation for brewery test and eval.

vLLM is a big optional dependency, so everything here degrades to the plain transformers
generation path when it is not installed. With it, prompts are generated in one batched
call (continuous batching), a LoRA adapter can be attached without merging, and
speculative decoding can be enabled with a draft model.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from typing import Any

log = logging.getLogger("brewery.vllm")


def vllm_available() -> bool:
    """Whether vLLM is installed in this environment."""
    return importlib.util.find_spec("vllm") is not None


def sampling_kwargs(sampling: dict[str, Any]) -> dict[str, Any]:
    """Translate a profile sampling block (temperature/top_p/top_k/...) to vLLM SamplingParams kwargs."""
    out: dict[str, Any] = {}
    for key in ("temperature", "top_p", "top_k", "repetition_penalty", "min_p"):
        if key in sampling and sampling[key] is not None:
            out[key] = sampling[key]
    return out


def make_llm(model_id: str, *, adapter_path: str | None = None, max_lora_rank: int = 16, dtype: str = "bfloat16", max_model_len: int | None = None, tensor_parallel_size: int = 1, speculative_model: str | None = None, num_speculative_tokens: int = 5, gpu_memory_utilization: float | None = None, trust_remote_code: bool = False) -> Any:
    """Build a vLLM LLM: LoRA stays unmerged, an optional draft model enables speculative decoding."""
    from vllm import LLM

    if gpu_memory_utilization is None:
        gpu_memory_utilization = float(os.environ.get("BREWERY_VLLM_GPU_MEMORY_UTILIZATION", "0.85"))
    kwargs: dict[str, Any] = {"model": model_id, "dtype": dtype, "tensor_parallel_size": tensor_parallel_size, "gpu_memory_utilization": gpu_memory_utilization}
    if trust_remote_code:
        kwargs["trust_remote_code"] = True
    if max_model_len:
        kwargs["max_model_len"] = max_model_len
    if adapter_path:
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = max_lora_rank
        kwargs["max_loras"] = 1
    if speculative_model:
        kwargs["speculative_config"] = {"model": speculative_model, "num_speculative_tokens": num_speculative_tokens}
    return LLM(**kwargs)


def generate_batch_details(model_id: str, prompts: list[str], *, adapter_path: str | None = None, adapter_name: str = "brewery", sampling: dict[str, Any] | None = None, max_new_tokens: int | list[int] = 256, stop_token_ids: list[int] | None = None, speculative_model: str | None = None, llm: Any = None) -> list[dict[str, Any]] | None:
    """Generate completions plus finish metadata in a single batched vLLM call.

    Returns None when vLLM is not installed so callers can fall back to transformers.
    """
    if llm is None and not vllm_available():
        return None
    from vllm import SamplingParams

    if llm is None:
        llm = make_llm(model_id, adapter_path=adapter_path, speculative_model=speculative_model)
    extra = sampling_kwargs(sampling or {})
    if isinstance(max_new_tokens, list):
        params = [SamplingParams(max_tokens=int(m), stop_token_ids=stop_token_ids or None, **extra) for m in max_new_tokens]
    else:
        params = [SamplingParams(max_tokens=int(max_new_tokens), stop_token_ids=stop_token_ids or None, **extra) for _ in prompts]
    kwargs: dict[str, Any] = {}
    if adapter_path:
        from vllm.lora.request import LoRARequest

        kwargs["lora_request"] = LoRARequest(adapter_name, 1, adapter_path)
    outputs = llm.generate(prompts, params, **kwargs)
    rows: list[dict[str, Any]] = []
    for output in outputs:
        completion = output.outputs[0] if output.outputs else None
        token_ids = getattr(completion, "token_ids", None) if completion is not None else None
        rows.append(
            {
                "text": completion.text.strip() if completion is not None else "",
                "finish_reason": getattr(completion, "finish_reason", None) if completion is not None else None,
                "token_count": len(token_ids) if token_ids is not None else None,
            }
        )
    return rows


def generate_batch(model_id: str, prompts: list[str], *, adapter_path: str | None = None, adapter_name: str = "brewery", sampling: dict[str, Any] | None = None, max_new_tokens: int | list[int] = 256, stop_token_ids: list[int] | None = None, speculative_model: str | None = None, llm: Any = None) -> list[str] | None:
    """Generate one completion per prompt in a single batched vLLM call.

    Returns None when vLLM is not installed so callers can fall back to transformers.
    """
    details = generate_batch_details(
        model_id, prompts, adapter_path=adapter_path, adapter_name=adapter_name, sampling=sampling,
        max_new_tokens=max_new_tokens, stop_token_ids=stop_token_ids, speculative_model=speculative_model, llm=llm,
    )
    if details is None:
        return None
    return [row["text"] for row in details]
