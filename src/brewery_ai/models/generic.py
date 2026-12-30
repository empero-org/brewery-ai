"""Generic model resolution for Hugging Face text models without a shipped profile.

The curated profiles in ``profiles/*.yaml`` carry hand-checked guidelines and licence rules.
This module builds a conservative profile on the fly from the Hub metadata and the model's
``AutoConfig`` / tokenizer, so a user can name any decoder-only text model and still get a
guided recipe. Curated profiles always win; the generic profile is the fallback.
"""

from __future__ import annotations

import re
from typing import Any

from brewery_ai.models.schema import LicenseInfo, ModelProfile, Variant

# Common projection names across decoder-only architectures. The trainer turns these into a
# PEFT regex, so a broad list is safe: only modules that actually exist are matched.
COMMON_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "c_attn", "c_proj", "c_fc",
    "query_key_value", "dense", "fc1", "fc2",
]

_LICENSES: dict[str, dict[str, Any]] = {
    "apache-2.0": {"id": "apache-2.0", "name": "Apache License 2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0", "hub_id": "apache-2.0"},
    "mit": {"id": "mit", "name": "MIT License", "url": "https://opensource.org/licenses/MIT", "hub_id": "mit"},
    "bsd-3-clause": {"id": "bsd-3-clause", "name": "BSD 3-Clause License", "url": "https://opensource.org/licenses/BSD-3-Clause", "hub_id": "bsd-3-clause"},
    "llama3": {"id": "llama3", "name": "Llama 3 Community License", "url": "https://llama.meta.com/llama3/license/", "hub_id": "llama3", "name_prefix": "Llama", "attribution": "Built with Llama", "notice": "Built with Llama. Llama 3 is licensed under the Llama 3 Community License."},
    "gemma": {"id": "gemma", "name": "Gemma Terms of Use", "url": "https://ai.google.dev/gemma/terms", "hub_id": "gemma", "attribution": "Built with Gemma", "notice": "Built with Gemma. Gemma is licensed under the Gemma Terms of Use."},
    "cc-by-nc-4.0": {"id": "cc-by-nc-4.0", "name": "CC BY-NC 4.0", "url": "https://creativecommons.org/licenses/by-nc/4.0/", "hub_id": "cc-by-nc-4.0", "noncommercial": True},
    "cc-by-4.0": {"id": "cc-by-4.0", "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/", "hub_id": "cc-by-4.0"},
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "model"


def _license_info(model_id: str, card: dict[str, Any] | None) -> LicenseInfo:
    raw = (card or {}).get("license")
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    key = str(raw or "").lower().strip()
    if key in _LICENSES:
        return LicenseInfo(**_LICENSES[key])
    # Llama/Gemma cards often use "llama3.1" / "gemma-3" style ids.
    if key.startswith("llama"):
        return LicenseInfo(**_LICENSES["llama3"])
    if key.startswith("gemma"):
        return LicenseInfo(**_LICENSES["gemma"])
    return LicenseInfo(
        id=key or "other",
        name=f"{raw} licence" if raw else "Unknown licence (see model card)",
        url=f"https://huggingface.co/{model_id}",
        hub_id=key or "other",
        notice=f"Licence taken from the Hugging Face model card for {model_id}; check it before publishing.",
    )


def _detect_chat_format(tokenizer: Any) -> dict[str, Any]:
    template = getattr(tokenizer, "chat_template", None) or ""
    if isinstance(template, list):
        template = template[0] if template else ""
    template = str(template)
    candidates = [
        ("<|im_start|>assistant", "<|im_start|>assistant\n", ["<|im_end|>"]),
        ("<｜Assistant｜>", "<｜Assistant｜>", ["<｜end▁of▁sentence｜>"]),
        ("[/INST]", "[/INST]", ["</s>"]),
        ("<|assistant|>", "<|assistant|>\n", ["<|end|>", "<|endoftext|>", "</s>"]),
        ("<start_of_turn>model", "<start_of_turn>model\n", ["<end_of_turn>"]),
        ("### Assistant:", "### Assistant:", ["\n\n"]),
        ("<|start_header_id|>assistant<|end_header_id|>", "<|start_header_id|>assistant<|end_header_id|>\n\n", ["<|eot_id|>"]),
    ]
    for needle, header, ends in candidates:
        if needle in template:
            return {"assistant_header": header, "turn_end": ends, "reasoning": "none", "tools": "inline", "mid_system": "merge", "documents": "inline"}
    return {"assistant_header": "<|assistant|>\n", "turn_end": ["<|end|>", "<|endoftext|>", "</s>"], "reasoning": "none", "tools": "inline", "mid_system": "merge", "documents": "inline"}


def _first(config: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return value
    return default


def _params_b(config: Any, info: Any) -> float:
    total = getattr(getattr(info, "safetensors", None), "total", None)
    if total:
        return round(float(total) / 1e9, 3)
    hidden = int(_first(config, "hidden_size", "n_embd", "d_model", default=0) or 0)
    layers = int(_first(config, "num_hidden_layers", "n_layer", "num_layers", default=0) or 0)
    vocab = int(_first(config, "vocab_size", default=0) or 0)
    intermediate = int(_first(config, "intermediate_size", "n_inner", "ffn_dim", default=hidden * 4) or hidden * 4)
    if not hidden or not layers:
        return 0.0
    # rough decoder-only estimate: embeddings + per-layer attention + MLP
    per_layer = 4 * hidden * hidden + 3 * hidden * intermediate
    return round((2 * vocab * hidden + layers * per_layer) / 1e9, 3)


def _variant(model_id: str, config: Any, info: Any) -> Variant:
    hidden = int(_first(config, "hidden_size", "n_embd", "d_model", default=0) or 0)
    heads = int(_first(config, "num_attention_heads", "n_head", default=0) or 0)
    kv_heads = int(_first(config, "num_key_value_heads", "n_head", default=heads) or heads)
    head_dim = int(_first(config, "head_dim", default=(hidden // heads if heads else 0)) or 0)
    repo = model_id.split("/")[-1]
    kind = "instruct" if any(k in repo.lower() for k in ("instruct", "chat", "-it", "_it", "sft")) else "base"
    experts = _first(config, "num_experts", "num_local_experts", "n_routed_experts", default=None)
    experts_per_token = _first(config, "num_experts_per_tok", "top_k", "num_experts_per_token", default=None)
    return Variant(
        id=model_id,
        label=repo,
        kind=kind,  # type: ignore[arg-type]
        params_b=_params_b(config, info),
        active_params_b=None,
        layers=int(_first(config, "num_hidden_layers", "n_layer", "num_layers", default=0) or 0) or None,
        hidden=hidden or None,
        intermediate=int(_first(config, "intermediate_size", "n_inner", "ffn_dim", default=0) or 0) or None,
        heads=heads or None,
        kv_heads=kv_heads or None,
        head_dim=head_dim or None,
        vocab=int(_first(config, "vocab_size", default=0) or 0) or None,
        context=int(_first(config, "max_position_embeddings", "n_positions", "seq_length", "max_seq_len", default=0) or 0) or None,
        tied_embeddings=bool(_first(config, "tie_word_embeddings", default=False)),
        experts=int(experts) if experts else None,
        experts_per_token=int(experts_per_token) if experts_per_token else None,
        gated=bool(getattr(info, "gated", False)),
        recommended=True,
        publisher=getattr(info, "author", None) or (model_id.split("/")[0] if "/" in model_id else None),
    )


def build_generic_profile(model_id: str, *, api: Any = None, config: Any = None, tokenizer: Any = None) -> ModelProfile:
    """Build a conservative :class:`ModelProfile` for an unlisted Hugging Face text model."""
    if "/" not in model_id:
        raise KeyError(f"{model_id!r} is not a shipped model and is not a Hugging Face repo id (expected 'org/name')")
    info: Any = None
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    try:
        info = api.model_info(model_id)
    except Exception as exc:  # noqa: BLE001 - network/auth failures become a clear message
        raise KeyError(f"could not read Hugging Face metadata for {model_id}: {exc}") from exc
    if config is None:
        from transformers import AutoConfig

        try:
            config = AutoConfig.from_pretrained(model_id)
        except Exception as exc:  # noqa: BLE001
            raise KeyError(f"could not load the model config for {model_id}: {exc}") from exc
    if tokenizer is None:
        from transformers import AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
        except Exception as exc:  # noqa: BLE001
            raise KeyError(f"could not load the tokenizer for {model_id}: {exc}") from exc
    if not getattr(tokenizer, "chat_template", None):
        raise KeyError(f"{model_id} has no chat template; add a profile with chat_template_from or use a chat model")
    card = getattr(info, "cardData", None) or {}
    author = getattr(info, "author", None) or (model_id.split("/")[0] if "/" in model_id else "Hugging Face")
    repo = model_id.split("/")[-1]
    auto_map = getattr(config, "auto_map", None) or {}
    loading: dict[str, Any] = {"auto_class": "causal_lm", "attn_implementation": "sdpa"}
    if auto_map:
        loading["trust_remote_code"] = True
    profile = ModelProfile(
        family=f"generic-{_slug(model_id)}",
        display_name=repo,
        vendor=author,
        modality="text",
        summary="Generic profile derived from Hugging Face metadata; guidelines are conservative defaults.",
        license=_license_info(model_id, card),
        requirements={"transformers": ">=4.51"},
        loading=loading,
        chat_format=_detect_chat_format(tokenizer),
        stop_tokens=[t for t in [getattr(tokenizer, "eos_token", None)] if t],
        lora_targets={"default": list(COMMON_LORA_TARGETS)},
        sampling={"default": {"temperature": 0.7, "top_p": 0.9}},
        guidelines={},
        notes=[
            "Generic profile: guidelines are conservative defaults from defaults.yaml; verify with a small run.",
            "Licence taken from Hugging Face metadata; check the model card before publishing.",
        ],
        variants=[_variant(model_id, config, info)],
    )
    return profile
