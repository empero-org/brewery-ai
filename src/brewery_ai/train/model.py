"""Loading base models and attaching adapters (worker side)."""

from __future__ import annotations

import importlib.util
import logging
import os
import re
from pathlib import Path
from typing import Any

import torch

from brewery_ai.hardware.kernels import LOW_PRECISION, attention_support, choose_attention, float8_recipe, low_precision_support

log = logging.getLogger("brewery.train")

SPECIAL_TOKEN_RE = re.compile(r"<\|[^|<>]+\|>|<[a-z_]+\|>|<\|[a-z_]+>|<(?:start|end)_of_turn>")


def hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def device_info() -> dict[str, Any]:
    if torch.cuda.is_available():
        bf16 = []
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                try:
                    bf16.append(torch.cuda.is_bf16_supported(including_emulation=False))
                except TypeError:  # PyTorch < 2.3 has no including_emulation
                    bf16.append(torch.cuda.is_bf16_supported())
        return {"device": "cuda", "count": torch.cuda.device_count(), "bf16": all(bf16)}
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return {"device": "mps", "count": 1, "bf16": False}
    return {"device": "cpu", "count": 0, "bf16": False}


def _auto_precision(dev: dict[str, Any], model_info: Any) -> str:
    if dev["device"] == "cuda":
        if dev["bf16"]:
            return "bf16"
        if model_info.profile.loading.get("bf16_required"):
            raise RuntimeError(
                f"{model_info.profile.display_name} needs a GPU with bf16 support; "
                "this GPU only has fp16, where the model's activations overflow."
            )
        return "fp16"
    return "fp32"


def resolve_precision(requested: str, model_info: Any) -> str:
    dev = device_info()
    if requested == "auto":
        return _auto_precision(dev, model_info)
    if requested in LOW_PRECISION:
        ok, reason = low_precision_support(requested)
        if not ok:
            fallback = _auto_precision(dev, model_info)
            log.warning("precision %s is not available here (%s); falling back to %s", requested, reason, fallback)
            return fallback
    return requested


def torch_dtype(precision: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
        # low-precision formats keep bf16 weights: fp8 casts per matmul, MX/NVFP4 fake-quantise
        "fp8": torch.bfloat16,
        "mxfp8": torch.bfloat16,
        "nvfp4": torch.bfloat16,
    }[precision]


def apply_low_precision(model: Any, precision: str) -> None:
    """Switch a loaded bf16 model into a low-precision training format (torchao).

    fp8 replaces the linear layers with float8 matmuls (Ada and newer). mxfp8 and nvfp4
    are quantisation-aware training: weights and activations are fake-quantised to the
    Blackwell block-scaled format every forward while the compute stays bf16, so the
    trained model is ready for that format at inference.
    """
    if precision == "fp8":
        from torchao.float8 import Float8LinearConfig, Float8LinearRecipeName, convert_to_float8_training

        cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
        recipe = Float8LinearRecipeName(float8_recipe(cap))
        convert_to_float8_training(model, config=Float8LinearConfig.from_recipe_name(recipe))
        return
    if precision in ("mxfp8", "nvfp4"):
        from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig, NVFP4DynamicActivationNVFP4WeightConfig
        from torchao.quantization import quantize_
        from torchao.quantization.qat import QATConfig

        base = MXDynamicActivationMXWeightConfig() if precision == "mxfp8" else NVFP4DynamicActivationNVFP4WeightConfig()
        quantize_(model, QATConfig(base, step="prepare"))
        return
    raise ValueError(f"not a low-precision training format: {precision}")


def load_tokenizer(model_info: Any, source: str | None = None) -> Any:
    """Tokenizer of the base model (or of an earlier stage's output folder ``source``)."""
    from transformers import AutoTokenizer

    loading = getattr(getattr(model_info, "profile", None), "loading", None) or {}
    kwargs: dict[str, Any] = {"token": hf_token()}
    if loading.get("tokenizer_subfolder"):
        kwargs["subfolder"] = loading["tokenizer_subfolder"]
    if loading.get("trust_remote_code"):
        kwargs["trust_remote_code"] = True
    tok = AutoTokenizer.from_pretrained(source or model_info.id, **kwargs)
    donor_id = model_info.variant.chat_template_from
    if donor_id and donor_id != model_info.id and not getattr(tok, "chat_template", None):
        donor = AutoTokenizer.from_pretrained(donor_id, token=hf_token())
        tok.chat_template = donor.chat_template
    if not getattr(tok, "chat_template", None) and model_info.modality == "text":
        raise RuntimeError(f"{model_info.id} has no chat template; set chat_template_from in its profile")
    if tok.pad_token is None:
        wanted = model_info.profile.loading.get("pad_token")
        if wanted and tok.convert_tokens_to_ids(wanted) not in (None, tok.unk_token_id):
            tok.pad_token = wanted
        else:
            tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def stop_token_ids(tokenizer: Any, model_info: Any) -> list[int]:
    ids: list[int] = []
    for t in model_info.profile.stop_tokens:
        i = tokenizer.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tokenizer.unk_token_id and i not in ids:
            ids.append(i)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in ids:
        ids.append(tokenizer.eos_token_id)
    return ids


def load_extra_kwargs(model_info: Any) -> dict[str, Any]:
    """Extra ``from_pretrained`` kwargs the profile declares under ``loading`` (e.g. ``trust_remote_code``).

    Custom remote-code architectures (Quark and friends) need ``trust_remote_code=True``; a job
    embeds a snapshot of its profile, so remote workers get the flag too. It is only ever enabled
    by an explicit profile declaration - never implicitly - because remote code executes the
    repository's own Python.
    """
    loading = getattr(getattr(model_info, "profile", None), "loading", None) or {}
    extra: dict[str, Any] = {}
    if loading.get("trust_remote_code"):
        extra["trust_remote_code"] = True
    return extra


def resolve_attention(requested: str | None, model_info: Any) -> str:
    """Pick the attention implementation: explicit, profile default, or auto (best installed).

    An implementation this machine cannot run (wrong GPU generation, package missing) warns
    and falls back to sdpa instead of failing the run at load time.
    """
    attn = requested or model_info.profile.loading.get("attn_implementation", "sdpa")
    if attn == "auto":
        return choose_attention()
    ok, reason = attention_support(attn)
    if not ok:
        log.warning("attention %s is not available here (%s); using sdpa", attn, reason)
        return "sdpa"
    return attn


def liger_available() -> bool:
    """Whether liger-kernel can run here (the package is installed and there is a CUDA GPU)."""
    return torch.cuda.is_available() and importlib.util.find_spec("liger_kernel") is not None


def apply_liger(model: Any) -> bool:
    """Patch the model with liger-kernel fused kernels (linear CE, RMSNorm, RoPE, SwiGLU).

    Returns True when the architecture has a liger patch. The fused linear cross-entropy
    keeps the logits from ever being materialised, so it replaces the chunked CE trainer
    as well. Unknown architectures (or a missing package) warn and keep the stock kernels.
    """
    if not liger_available():
        log.warning("liger-kernel is not installed here (or there is no CUDA GPU); keeping the stock kernels")
        return False
    try:
        import inspect

        import liger_kernel.transformers as lt
    except Exception as exc:  # noqa: BLE001 - a broken install must not kill the run
        log.warning("liger-kernel could not be imported (%s); keeping the stock kernels", exc)
        return False
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    fn = getattr(lt, f"apply_liger_kernel_to_{model_type}", None)
    if fn is None:
        log.warning("liger-kernel has no patch for model type %r; keeping the stock kernels", model_type)
        return False
    wanted = {"fused_linear_cross_entropy": True, "rms_norm": True, "rope": True, "swiglu": True, "model": model}
    params = inspect.signature(fn).parameters
    fn(**{k: v for k, v in wanted.items() if k in params})
    return True


def nvfp4_weight_support() -> tuple[bool, str]:
    """Whether torchao can quantise the frozen base weights to NVFP4 here (Blackwell + mslk)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False, "needs a CUDA GPU"
        cap = tuple(torch.cuda.get_device_capability(0))
    except Exception as exc:
        return False, str(exc)
    if cap.__lt__((10, 0)):
        return False, f"needs Blackwell (compute capability 10.0+), this GPU is sm_{cap[0]}{cap[1]}"
    if importlib.util.find_spec("torchao") is None:
        return False, "needs torchao"
    if importlib.util.find_spec("mslk") is None:
        return False, "needs the mslk package (NVFP4 kernels)"
    return True, ""


def configure_moe_aux_loss(model: Any, coef: float) -> bool:
    """Turn on the router load-balancing auxiliary loss for MoE models.

    MoE models add ``coef * aux_loss`` to the LM loss themselves when output_router_logits
    is on; dense models have no router, so this returns False.
    """
    cfg = getattr(model, "config", None)
    if cfg is None or not hasattr(cfg, "output_router_logits"):
        return False
    cfg.output_router_logits = True
    cfg.router_aux_loss_coef = float(coef)
    return True


def apply_rope_scaling(model: Any, factor: float) -> None:
    """Extend the context window with YaRN RoPE scaling (factor x the trained length).

    Sets the transformers rope_scaling block and stretches max_position_embeddings so the
    attention mask allows the longer sequences. Meant for continued pre-training.
    """
    cfg = model.config
    orig = int(getattr(cfg, "max_position_embeddings", 0) or 0)
    if orig.__le__(0):
        raise ValueError("this model has no max_position_embeddings to scale")
    cfg.rope_scaling = {"rope_type": "yarn", "factor": float(factor), "original_max_position_embeddings": orig}
    cfg.max_position_embeddings = int(orig * factor)


def _check_download_space(model_info: Any, source: str | None) -> None:
    """Refuse to start a download the disk cannot hold.

    Filling the disk takes the whole machine down and the run with it, and the failure
    arrives only after gigabytes have been written. The check is skipped when the size
    is not known (an unknown size must not block a download) or when the weights are
    already on disk.
    """
    if source:
        return  # a local folder, not a download
    from brewery_ai.hardware.disk import check_free_space, model_download_gb

    params_b = getattr(getattr(model_info, "variant", None), "params_b", None) or getattr(model_info, "params_b", None)
    needed = model_download_gb(getattr(model_info, "id", ""), params_b)
    if needed <= 0:
        return
    cache = os.environ.get("HF_HOME") or os.environ.get("TRANSFORMERS_CACHE") or os.path.join(Path.home(), ".cache", "huggingface")
    check_free_space(cache, needed, what=f"the download of {getattr(model_info, 'id', 'the base model')}")


def load_model(model_info: Any, method: str, precision: str, attn_implementation: str | None = None, source: str | None = None, quant: str = "nf4") -> Any:
    from transformers import AutoModelForCausalLM

    loading = getattr(getattr(model_info, "profile", None), "loading", None) or {}
    auto_class = str(loading.get("auto_class") or "causal_lm").lower()
    if auto_class in ("image_text_to_text", "conditional_generation"):
        from transformers import AutoModelForImageTextToText

        model_cls: Any = AutoModelForImageTextToText
    else:
        model_cls = AutoModelForCausalLM

    dtype = torch_dtype(precision)
    attn = resolve_attention(attn_implementation, model_info)
    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "attn_implementation": attn,
        "token": hf_token(),
    }
    dev = device_info()
    if dev["device"] == "cuda":
        kwargs["device_map"] = {"": int(os.environ.get("LOCAL_RANK", 0))}
    nvfp4 = False
    if method == "qlora":
        if dev["device"] != "cuda":
            raise RuntimeError("QLoRA needs a CUDA or ROCm GPU (bitsandbytes multi-backend). Use LoRA on this machine.")
        if quant == "nvfp4":
            ok, reason = nvfp4_weight_support()
            if ok:
                nvfp4 = True
            else:
                log.warning("nvfp4 weight quantization is not available here (%s); using nf4 instead", reason)
        if not nvfp4:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
                # Keep the 4-bit payload in uint8. Using bf16 here doubles the
                # memory footprint and makes 8B QLoRA runs OOM on smaller GPUs.
                bnb_4bit_quant_storage=torch.uint8,
            )
    kwargs.update(load_extra_kwargs(model_info))
    _check_download_space(model_info, source)
    model: Any = model_cls.from_pretrained(source or model_info.id, **kwargs)
    model._brewery_quant = "nvfp4" if nvfp4 else ("nf4" if method == "qlora" else None)
    model.config.use_cache = False
    if nvfp4:
        from torchao.prototype.mx_formats import NVFP4WeightOnlyConfig
        from torchao.quantization import quantize_

        quantize_(model, NVFP4WeightOnlyConfig())
    if precision in LOW_PRECISION:
        apply_low_precision(model, precision)
    return model


def control_token_ids(tokenizer: Any, model_info: Any) -> list[int]:
    fmt = model_info.chat_format_dict()
    texts = [fmt.get("assistant_header", ""), *fmt.get("turn_end", []), *model_info.profile.stop_tokens]
    ids: set[int] = set()
    for text in texts:
        for tok in SPECIAL_TOKEN_RE.findall(text or ""):
            i = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(i, int) and i != tokenizer.unk_token_id:
                ids.add(i)
    return sorted(ids)


@torch.no_grad()
def fix_untrained_tokens(model: Any, tokenizer: Any, model_info: Any) -> list[int]:
    """Give *untrained* chat-control token rows of a base model the mean embedding.

    Base checkpoints (e.g. Llama 3.x) ship zero or identical placeholder rows
    for ``<|eot_id|>`` and friends; with the instruct chat template those rows
    would produce NaNs or never be learnable through LoRA. Rows that look
    trained (e.g. after an earlier full fine-tuning stage) are left alone.
    """
    ids = control_token_ids(tokenizer, model_info)
    if not ids:
        return []
    fixed: set[int] = set()
    for emb in {id(m): m for m in (model.get_input_embeddings(), model.get_output_embeddings()) if m is not None}.values():
        w = emb.weight
        if getattr(w, "dtype", None) not in (torch.float32, torch.float16, torch.bfloat16):
            continue  # quantized; leave it
        norms = w.float().norm(dim=-1)
        median = norms.median()
        rows = w[ids].float()
        untrained = []
        for j, tid in enumerate(ids):
            tiny = norms[tid] < 0.05 * median
            duplicate = any(k != j and torch.allclose(rows[j], rows[k]) for k in range(len(ids)))
            if tiny or duplicate:
                untrained.append(tid)
        if not untrained:
            continue
        keep = torch.ones(w.shape[0], dtype=torch.bool, device=w.device)
        keep[ids] = False
        mean = w[keep].float().mean(dim=0)
        w[untrained] = mean.to(w.dtype)
        fixed.update(untrained)
    if fixed:
        log.info("initialised %d untrained chat-control token embeddings to the mean", len(fixed))
    return sorted(fixed)


def lora_target_regex(model: Any, names: list[str]) -> str:
    """Build a PEFT full-match regex for the named projections.

    Multimodal checkpoints (Gemma 3/4 load as ConditionalGeneration) are
    restricted to the language model so vision/audio towers stay untouched.
    """
    alternatives = "|".join(re.escape(n) for n in names)
    multimodal = any(".language_model." in f".{n}." for n, _ in model.named_modules())
    if multimodal:
        return rf".*language_model.*\.({alternatives})"
    return rf"(.*\.)?({alternatives})"


def _module_name(model: Any, module: Any) -> str | None:
    return next((n.rsplit(".", 1)[-1] for n, m in model.named_modules() if m is module), None)


def apply_lora(model: Any, job: Any, model_info: Any, token_ids: list[int] | None = None) -> Any:
    """Wrap ``model`` with LoRA. ``token_ids`` (rows repaired by fix_untrained_tokens) become trainable
    token rows that are saved inside the adapter, so the repair survives loading onto the original base."""
    from peft import LoraConfig, VeraConfig, get_peft_model

    settings = job.lora
    names = settings.targets if isinstance(settings.targets, list) else model_info.lora_targets(settings.targets)
    if getattr(settings, "variant", "lora") == "vera":
        if job.runtime.gradient_checkpointing:
            model.enable_input_require_grads()
        return get_peft_model(model, VeraConfig(r=settings.rank, target_modules=lora_target_regex(model, names), vera_dropout=settings.dropout, task_type="CAUSAL_LM"))
    config_kwargs: dict[str, Any] = {
        "r": settings.rank,
        "lora_alpha": settings.alpha,
        "lora_dropout": settings.dropout,
        "target_modules": lora_target_regex(model, names),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "use_rslora": settings.use_rslora,
        "use_dora": settings.use_dora,
    }
    if getattr(settings, "init", "default") != "default":
        config_kwargs["init_lora_weights"] = settings.init
    if settings.train_experts:
        params = model_info.profile.pipeline.get("expert_parameters") or ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
        config_kwargs["target_parameters"] = params
    if settings.train_embeddings:
        config_kwargs["modules_to_save"] = ["embed_tokens", "lm_head"]
        if model_info.variant.tied_embeddings:
            config_kwargs["ensure_weight_tying"] = True
    elif token_ids:
        inp, out = model.get_input_embeddings(), model.get_output_embeddings()
        names = {_module_name(model, inp): list(token_ids)}
        if out is not None and out.weight is not inp.weight:  # untied head: its rows were repaired too
            names[_module_name(model, out)] = list(token_ids)
        if None not in names:
            config_kwargs["trainable_token_indices"] = names
    if job.runtime.gradient_checkpointing:
        model.enable_input_require_grads()
    peft_model = get_peft_model(model, LoraConfig(**config_kwargs))
    return peft_model


def loraplus_param_groups(model: Any, optimizer: Any, ratio: float) -> Any:
    """LoRA+: split the optimizer groups so the lora_B (up-projection) matrices train at ratio x the LR.

    The A matrices are randomly initialised and the B matrices are zero, so giving B the
    higher learning rate lets it catch up faster (Hayou et al., 2024).
    """
    if not ratio or ratio == 1.0:
        return optimizer
    names = {id(p): n for n, p in model.named_parameters()}
    groups = []
    for group in optimizer.param_groups:
        up = [p for p in group["params"] if ".lora_B." in names.get(id(p), "")]
        rest = [p for p in group["params"] if ".lora_B." not in names.get(id(p), "")]
        if rest:
            groups.append(dict(group, params=rest))
        if up:
            higher = dict(group, params=up, lr=group["lr"] * ratio)
            higher.pop("initial_lr", None)
            groups.append(higher)
    optimizer.param_groups = groups
    return optimizer


def count_parameters(model: Any) -> tuple[int, int]:
    trainable = total = 0
    for p in model.parameters():
        n = p.numel()
        if hasattr(p, "ds_numel"):
            n = p.ds_numel
        if p.__class__.__name__ == "Params4bit":
            n *= 2
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total
