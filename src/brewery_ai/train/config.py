"""Training job description (``job.yaml``) and the guideline checks behind it.

The agent never writes hyperparameters directly. It calls :func:`build_job`
with the base model, data statistics, hardware and a few optional overrides;
this module fills everything else from the model's guidelines, sizes batch and
accumulation to the GPU, and refuses values outside the hard bounds unless the
user explicitly granted an expert override.

Imported by both the control plane and the worker, so keep it light.
"""

from __future__ import annotations

import datetime as _dt
import math
import re
import secrets
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from brewery_ai import __version__
from brewery_ai.hardware.kernels import ATTENTION_IMPLS, LOW_PRECISION

COMPILE_MODES = ("default", "lite", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune")  # torch.compile modes

Method = Literal["lora", "qlora", "full"]
Objective = Literal["sft", "cpt", "dpo", "kto", "orpo", "rm", "grpo"]


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: str
    eval: str | None = None
    num_train: int | None = None
    num_eval: int | None = None
    max_seq_len: int = Field(default=2048, ge=0)  # 0 is legitimate for image jobs; text jobs are checked below
    overflow: Literal["drop", "truncate"] = "drop"
    reasoning: Literal["auto", "native", "inline", "drop"] = "auto"


class LoraSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int = Field(default=16, ge=1)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    targets: str | list[str] = "default"
    use_rslora: bool = False
    use_dora: bool = False
    train_experts: bool = False
    train_embeddings: bool = False
    init: Literal["default", "pissa", "olora", "eva", "loftq"] = "default"
    variant: Literal["lora", "vera"] = "lora"
    loraplus_lr_ratio: float | None = Field(default=None, ge=1.0, le=16.0)
    quant: Literal["nf4", "nvfp4"] = "nf4"


class OptimSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    learning_rate: float = Field(gt=0.0)
    epochs: float = Field(default=2.0, gt=0.0)
    max_steps: int | None = Field(default=None, ge=1)
    micro_batch_size: int = Field(default=1, ge=1)
    grad_accum: int = Field(default=16, ge=1)
    optimizer: str = "adamw_torch_fused"
    scheduler: str = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)


class RuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")


    precision: Literal["auto", "bf16", "fp16", "fp32", "fp8", "mxfp8", "nvfp4"] = "auto"
    backend: Literal["auto", "torch", "mlx"] = "auto"  # auto = MLX on Apple Silicon when installed, else PyTorch
    gradient_checkpointing: bool = True
    attn_implementation: str | None = None
    seed: int = 42
    logging_steps: int = Field(default=5, ge=1)
    num_workers: int = Field(default=0, ge=0)  # dataloader workers: 0 because the tokenized set lives in RAM and forking it is expensive
    eval_steps: int | None = Field(default=None, ge=1)
    save_steps: int | None = Field(default=None, ge=1)
    save_total_limit: int = Field(default=2, ge=0)
    num_gpus: int = Field(default=1, ge=1)
    preview: bool = False  # write a lightweight pre-training preview manifest before training
    fsdp: str | None = None  # FSDP sharding, e.g. "full_shard" or "full_shard auto_wrap"; needs >=2 GPUs + a distributed launch
    compile: bool = False  # torch.compile the model (much faster steps, ~4 min compile; opt-in)
    compile_mode: str | None = None  # torch.compile mode: "default", "lite", "reduce-overhead", "max-autotune-no-cudagraphs" or "max-autotune"
    chunked_ce: bool = False  # chunked cross-entropy (less VRAM, slower when the logits come back fp32)

    liger: bool = False  # liger-kernel fused linear CE, RMSNorm, RoPE and SwiGLU (needs liger-kernel + CUDA)

    auto_batch_size: bool = False  # probe the largest per-device batch size that fits before training
    best_checkpoint: bool = False  # load the checkpoint with the best eval loss at the end (needs eval data)
    early_stop_patience: int = Field(default=0, ge=0)  # stop after N evaluations without improvement (0 = off)
    packing: bool = False  # pack samples into one flat row (no padding; needs a flash-attention backend)
    activation_offload: bool = False  # park autograd-saved activations on the CPU between forward and backward
    rope_scaling: float | None = None  # YaRN RoPE scaling factor for long-context cpt/sft (e.g. 4.0)
    context_parallel: int = 1  # split the sequence across this many GPUs (needs context_parallel_size support)
    moe_aux_loss: float | None = None  # router load-balancing auxiliary loss coefficient for MoE models
    preference_loss: Literal["dpo", "simpo", "ipo"] = "dpo"  # loss for the dpo objective
    grpo_loss: Literal["grpo", "dr_grpo", "dapo"] = "grpo"  # advantage variant for the grpo objective
    force_render: bool = False  # ignore the render cache and re-tokenize from the sources
    deterministic: bool = False  # bitwise-reproducible kernels (torch.use_deterministic_algorithms + CUBLAS_WORKSPACE_CONFIG)


class DPOSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    beta: float = Field(default=0.1, gt=0.0)  # preference strength; 0 would switch DPO/KTO off, a negative value inverts the loss
    label_smoothing: float = 0.0  # >0 = conservative DPO for noisy preferences
    sft_weight: float = 0.0  # adds an NLL term on the chosen answers (RPO-style)


class GrpoSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rollouts: int = Field(default=4, ge=1)  # completions sampled per prompt (the GRPO group size)
    kl_beta: float = Field(default=0.04, ge=0.0)  # KL penalty against the reference policy (0 = off)
    max_samples: int = Field(default=10000, ge=1)  # cap on total rollout samples (cost guardrail)
    reward_preset: Literal["binary", "token_f1", "format_floor"] = "binary"
    format_floor: float = Field(default=0.1, ge=0.0, le=1.0)
    format_regex: str | None = None


class InitFrom(BaseModel):
    """Start from the result of an earlier stage instead of the base model."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    kind: Literal["adapter", "full"] = "adapter"


class ImageSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolution: int = 1024
    caption_dropout: float = 0.05
    trigger_word: str | None = None
    timestep_sampling: Literal["uniform", "shifted_logit_normal", "logit_normal"] = "uniform"
    sample_prompts: list[str] = Field(default_factory=list)  # previews during training (empty: a few training captions)
    sample_every: int | None = None  # steps between previews; None = with every checkpoint, 0 = off
    sample_steps: int = 30  # denoising steps per preview image
    cache_dtype: Literal["bf16", "fp16"] = "bf16"


class TrainJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brewery_version: str = Field(default=__version__, validation_alias=AliasChoices("brewery_version", "homebrew_version"))
    job_id: str
    project: str
    created: str = Field(default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
    base_model: str
    family: str
    modality: Literal["text", "image", "embedding"] = "text"
    objective: Objective = "sft"
    method: Method
    init_from: InitFrom | None = None
    stage: int | None = None
    data: DataConfig
    lora: LoraSettings | None = None
    dpo: DPOSettings | None = None
    grpo: GrpoSettings | None = None
    optim: OptimSettings
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    image: ImageSettings | None = None
    verifier: dict[str, Any] | None = None  # GRPO reward-verifier spec, see brewery_ai.verifiers.verifier_from_spec
    expert_override: bool = False
    notes: list[str] = Field(default_factory=list)
    model_profile: dict[str, Any] | None = None  # snapshot of the model profile (see registry.snapshot)

    def resolved_model(self) -> Any:
        from brewery_ai.models.registry import from_snapshot, get_model

        if self.model_profile:
            return from_snapshot(self.model_profile)
        return get_model(self.base_model)

    @property
    def effective_batch(self) -> int:
        return self.optim.micro_batch_size * self.optim.grad_accum * max(self.runtime.num_gpus, 1)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> TrainJob:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def make_job_id(project: str) -> str:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", project.lower()).strip("-")[:24] or "brew"
    return f"{stamp}-{slug}-{secrets.token_hex(3)}"


# --------------------------------------------------------------------------- #
# validation against guidelines
# --------------------------------------------------------------------------- #


def validate_job(job: TrainJob, model: Any) -> tuple[list[str], list[str]]:
    """Check a job against the model's guidelines. Returns ``(errors, warnings)``.

    ``model`` is a :class:`brewery_ai.models.schema.ResolvedModel`.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if job.objective != "sft" and not model.guidelines.objective_allowed(job.objective):
        errors.append(f"objective '{job.objective}' is not supported for {model.id}")
        return errors, warnings
    g = model.guidelines.for_method(job.method, job.objective)
    if not g.allowed:
        reason = " ".join(g.notes) or "not supported for this model"
        errors.append(f"method '{job.method}' is not allowed for {model.id}: {reason}")
        return errors, warnings
    if job.modality != model.modality:
        errors.append(f"{model.id} is a {model.modality} model but the job is for {job.modality}")
    if job.modality == "embedding" and job.method != "lora":
        errors.append("embedding training uses a LoRA adapter on the encoder backbone (method: lora)")
    if job.init_from is not None and job.modality == "image":
        errors.append("init_from is not supported for image jobs yet")
    if job.runtime.backend == "mlx":
        if job.modality != "text":
            errors.append("the MLX backend is for text models only")
        if job.objective not in ("sft", "grpo"):
            errors.append(f"the MLX backend supports sft and grpo only (objective: {job.objective})")
        if job.method not in ("lora", "qlora"):
            errors.append(f"the MLX backend fine-tunes with LoRA only (method: {job.method})")
        params = model.variant.params_b
        if params and params > 8.5:
            errors.append(f"the MLX backend is experimental for <=8B models ({model.id} is {params:g}B); use the PyTorch path")
        if job.runtime.num_gpus > 1:
            errors.append("the MLX backend runs on one Mac (num_gpus: 1)")
        if job.init_from is not None:
            errors.append("init_from is not supported for the MLX backend yet")

    def check(rng, value, name):
        if rng is None or value is None:
            return
        e, w = rng.check(value, name)
        errors.extend(e)
        warnings.extend(w)

    o = job.optim
    check(g.learning_rate, o.learning_rate, "learning_rate")
    check(g.warmup_ratio, o.warmup_ratio, "warmup_ratio")
    check(g.weight_decay, o.weight_decay, "weight_decay")
    check(g.max_grad_norm, o.max_grad_norm, "max_grad_norm")
    check(g.effective_batch, job.effective_batch, "effective_batch")
    if model.modality in ("text", "embedding"):
        check(g.epochs, o.epochs, "epochs")
        check(g.max_seq_len, job.data.max_seq_len, "max_seq_len")
        if job.data.max_seq_len < 1:
            errors.append("max_seq_len must be at least 1 for a text or embedding job")
        ctx = model.variant.context
        if ctx and job.data.max_seq_len > ctx:
            errors.append(f"max_seq_len={job.data.max_seq_len} exceeds the model's context window ({ctx})")
    else:
        check(g.max_steps, o.max_steps, "max_steps")
        if job.image is not None:
            check(g.resolution, job.image.resolution, "resolution")
            check(g.caption_dropout, job.image.caption_dropout, "caption_dropout")
    if g.optimizers and o.optimizer not in g.optimizers:
        errors.append(f"optimizer '{o.optimizer}' is not one of {g.optimizers}")
    if g.schedulers and o.scheduler not in g.schedulers:
        errors.append(f"scheduler '{o.scheduler}' is not one of {g.schedulers}")

    if job.method in ("lora", "qlora"):
        if job.lora is None:
            errors.append("LoRA settings are missing")
        else:
            check(g.rank, job.lora.rank, "lora.rank")
            check(g.dropout, job.lora.dropout, "lora.dropout")
            if g.alpha_ratio is not None and job.lora.rank:
                check(g.alpha_ratio, round(job.lora.alpha / job.lora.rank, 3), "lora.alpha/rank")
            if isinstance(job.lora.targets, str):
                if job.lora.targets not in model.lora_presets():
                    errors.append(f"unknown LoRA target preset '{job.lora.targets}'; options: {model.lora_presets()}")
            if job.lora.train_experts and not model.variant.is_moe:
                errors.append("train_experts only applies to mixture-of-experts models")
            if job.lora.train_experts and (job.lora.use_dora or job.lora.dropout):
                errors.append("expert LoRA does not support DoRA or dropout")
            if job.lora.variant == "vera" and (job.lora.use_dora or job.lora.train_experts):
                errors.append("VeRA does not support DoRA or expert LoRA")
            if job.lora.quant == "nvfp4" and job.method != "qlora":
                errors.append("qlora_quant nvfp4 only applies to QLoRA jobs")
    if job.objective in ("dpo", "kto", "orpo", "rm"):
        if job.dpo is None:
            errors.append(f"{job.objective.upper()} settings are missing")
        else:
            check(g.beta, job.dpo.beta, "dpo.beta")
            if not 0 <= job.dpo.label_smoothing < 0.5:
                errors.append("dpo.label_smoothing must be in [0, 0.5)")
    if job.objective == "grpo":
        if job.grpo is None:
            errors.append("GRPO settings are missing")
        elif job.grpo.rollouts < 2:
            errors.append("grpo.rollouts must be >= 2 (the group-relative advantage needs several samples)")
        elif not 0 <= job.grpo.kl_beta <= 1:
            errors.append("grpo.kl_beta must be in [0, 1]")
    if job.runtime.precision == "fp16" and model.profile.loading.get("bf16_required"):
        errors.append(f"{model.profile.display_name} overflows in fp16; use a GPU with bf16 support")
    if job.runtime.precision in LOW_PRECISION:
        if job.method == "qlora":
            errors.append(f"{job.runtime.precision} precision cannot be combined with QLoRA: the base is already 4-bit")
        if job.modality in ("image", "embedding"):
            errors.append(f"{job.runtime.precision} precision is for text training; {job.modality} training stays in bf16")
    if job.runtime.attn_implementation and job.runtime.attn_implementation not in ATTENTION_IMPLS:
        errors.append(f"unknown attention implementation '{job.runtime.attn_implementation}' (use one of: {', '.join(ATTENTION_IMPLS)})")
    elif job.runtime.attn_implementation:
        # reject an explicit kernel this GPU cannot run (e.g. flex_attention on consumer Blackwell)
        # instead of accepting the job and silently falling back to sdpa at load time
        try:
            import torch

            has_cuda = torch.cuda.is_available()
        except Exception:
            has_cuda = False
        if has_cuda:
            from brewery_ai.hardware.kernels import attention_support

            ok, reason = attention_support(job.runtime.attn_implementation)
            if not ok:
                errors.append(f"attention implementation '{job.runtime.attn_implementation}' is not available here: {reason}")
    if job.runtime.compile_mode and job.runtime.compile_mode not in COMPILE_MODES:
        errors.append(f"unknown compile_mode '{job.runtime.compile_mode}' (use one of: {', '.join(COMPILE_MODES)})")
    if job.runtime.packing and job.objective not in ("sft", "cpt"):
        errors.append("packing applies to sft and cpt objectives only")
    if job.runtime.rope_scaling is not None:
        if job.runtime.rope_scaling.__le__(1.0):
            errors.append("rope_scaling must be greater than 1.0")
        if job.objective not in ("cpt", "sft"):
            errors.append("rope_scaling (YaRN) applies to cpt and sft objectives only")
    if job.runtime.context_parallel.__lt__(1):
        errors.append("context_parallel must be at least 1")
    if job.runtime.moe_aux_loss is not None:
        if not model.variant.is_moe:
            errors.append("moe_aux_loss only applies to mixture-of-experts models")
        if job.runtime.moe_aux_loss.__lt__(0.0):
            errors.append("moe_aux_loss cannot be negative")

    if job.verifier is not None:
        from brewery_ai.verifiers import verifier_from_spec

        try:
            verifier_from_spec(job.verifier)
        except ValueError as exc:
            errors.append(f"verifier: {exc}")
    if job.runtime.fsdp and job.runtime.num_gpus < 2:
        errors.append("FSDP sharding needs at least 2 GPUs (set runtime.num_gpus and run on a multi-GPU box)")
    if not job.data.eval:
        if job.runtime.eval_steps is not None:
            warnings.append("eval_steps is set but the job has no eval data (data.eval); it will be ignored")
        if job.runtime.best_checkpoint:
            warnings.append("best_checkpoint is set but the job has no eval data (data.eval); it will be ignored")
        if int(getattr(job.runtime, "early_stop_patience", 0) or 0) > 0:
            warnings.append("early_stop_patience is set but the job has no eval data (data.eval); it will be ignored")

    if job.expert_override and errors:
        warnings.extend(f"(expert override) {e}" for e in errors if "not allowed" not in e and "context window" not in e)
        errors = [e for e in errors if "not allowed" in e or "context window" in e]
    return errors, warnings


def missing_profile_packages(model: Any) -> list[str]:
    """Profile packages (e.g. flash-linear-attention) that are not installed on this machine.

    The remote bootstrap installs them on a rented worker; a local run has to have them itself,
    otherwise the model silently falls back to a much slower PyTorch implementation.
    """
    packages = list(model.profile.requirements.get("packages") or [])
    if not packages:
        return []
    from brewery_ai.remote.bootstrap import check_local_worker

    return [name for name in check_local_worker(packages)["missing"] if name != "torch"]


# --------------------------------------------------------------------------- #
# building a job from guidelines
# --------------------------------------------------------------------------- #


def _default(rng, fallback):
    return fallback if rng is None or rng.default is None else rng.default


def _format_validation_error(exc: ValidationError) -> str:
    """A readable one-line message for an invalid override value (instead of a raw pydantic traceback)."""
    parts = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "invalid override: " + "; ".join(parts)


def total_steps(job: TrainJob) -> int:
    if job.optim.max_steps:
        return int(job.optim.max_steps)
    n = job.data.num_train or 0
    per_step = max(job.effective_batch, 1)
    return max(1, math.ceil(n * job.optim.epochs / per_step))


COMPILE_HINT_MIN_STEPS = 1600


def compile_hint(steps: int | None) -> str | None:
    """Advice for --compile once a run has enough steps to amortise the warmup.

    Measured on Quark-150M (RTX 5070 Ti Laptop): 0.70 s/step default vs 0.50 s/step with
    --compile (~29% faster steps) after a ~327 s compile; the break-even is ~1,600 steps.
    """
    if not steps or steps < COMPILE_HINT_MIN_STEPS:
        return None
    return f"hint: {steps} optimizer steps - --compile usually pays off here (measured 0.70 -> 0.50 s/step on Quark-150M, ~29% faster after ~327 s compile; break-even ~1,600 steps)"


def compile_hint_for_job(job: TrainJob) -> str | None:
    "The --compile hint for a job, or None when it is already on or the job is short."
    if job.runtime.compile:
        return None
    return compile_hint(total_steps(job))


def build_job(
    *,
    model: Any,
    project: str,
    method: str,
    objective: str = "sft",
    init_from: dict[str, Any] | None = None,
    stage: int | None = None,
    train_path: str,
    eval_path: str | None,
    num_train: int,
    num_eval: int | None = None,
    vram_gb: float | None = None,
    num_gpus: int = 1,
    bf16: bool = True,
    p95_tokens: int | None = None,
    overrides: dict[str, Any] | None = None,
    expert_override: bool = False,
    _allow_fallback: bool = True,
) -> tuple[TrainJob, dict[str, Any]]:
    """Fill a :class:`TrainJob` from guidelines + overrides and size it to the hardware.

    Returns the job and a report with ``errors``, ``warnings``, ``fit`` and
    ``steps`` for the agent to present.
    """
    from brewery_ai.hardware.estimate import TrainShape, autofit
    from brewery_ai.models.registry import snapshot

    overrides = dict(overrides or {})
    g = model.guidelines.for_method(method, objective)
    image = model.modality == "image"
    report: dict[str, Any] = {"warnings": [], "errors": []}
    if image and objective != "sft":
        report["errors"].append("image models only support LoRA fine-tuning (objective 'sft')")
    if image and num_gpus > 1:  # the image trainer is single-process; extra GPUs would sit idle or collide
        report["warnings"].append(f"image LoRA training uses one GPU; the other {num_gpus - 1} stay idle")
        num_gpus = 1

    # sequence length: cover ~95% of samples, rounded up to a power-of-two-ish bucket
    if image:
        seq_len = int(overrides.pop("resolution", _default(g.resolution, 1024)))
    else:
        default_len = int(_default(g.max_seq_len, 2048))
        if p95_tokens:
            bucket = 256
            while bucket < p95_tokens and bucket < 32768:
                bucket *= 2
            default_len = max(512, bucket)
            if model.variant.context:
                default_len = min(default_len, model.variant.context)
        seq_len = int(overrides.pop("max_seq_len", default_len))

    rank = int(overrides.pop("lora_rank", _default(g.rank, 16)))
    alpha_ratio = float(_default(g.alpha_ratio, 2))
    alpha = int(overrides.pop("lora_alpha", max(1, round(rank * alpha_ratio))))
    optimizer = overrides.pop("optimizer", g.default_optimizer or "adamw_torch_fused")
    if not bf16 and optimizer == "adamw_torch_fused":
        optimizer = "adamw_torch"
    effective = int(overrides.pop("effective_batch", _default(g.effective_batch, 16)))
    if not image and num_train and effective > max(num_train // 4, 1):
        effective = max(1, min(effective, max(num_train // 4, 1)))
        report["warnings"].append(f"small dataset: effective batch lowered to {effective} so training still takes several steps")

    lora_targets = overrides.pop("lora_targets", "default")
    precision = overrides.pop("precision", "auto")
    packing = bool(overrides.pop("packing", False))
    gc_override = overrides.get("gradient_checkpointing")
    shape = TrainShape(
        method=method,
        objective=objective,
        seq_len=seq_len,
        lora_rank=rank,
        lora_preset=lora_targets if isinstance(lora_targets, str) else "default",
        optimizer=optimizer,
        precision=precision,
        packing=packing,
        gradient_checkpointing=bool(gc_override) if gc_override is not None else bool(model.profile.loading.get("gradient_checkpointing", True)),
    )
    micro = overrides.pop("micro_batch_size", None)
    accum = overrides.pop("grad_accum", None)
    fit = None
    if vram_gb:
        fit = autofit(model, shape, vram_gb, effective, num_gpus)
        # Gradient checkpointing costs ~20-28% throughput and is only needed when the run
        # does not fit without it: turn it off when the same micro batch still fits with
        # headroom (measured on a GB10: 0.6B 2439 -> 2932 tok/s, 14B 269 -> 358).
        if fit.ok and shape.gradient_checkpointing and "gradient_checkpointing" not in overrides:
            off_shape = TrainShape(**{**shape.__dict__, "gradient_checkpointing": False})
            off_fit = autofit(model, off_shape, vram_gb, effective, num_gpus)
            if off_fit.ok and off_fit.micro_batch >= fit.micro_batch and off_fit.memory.total_gb <= 0.8 * vram_gb:
                shape = off_shape
                fit = off_fit
                overrides["gradient_checkpointing"] = False
                report["warnings"].append("gradient checkpointing turned off: the run fits without it and it costs ~20-28% throughput")
        report["fit"] = fit.to_dict()
        if not fit.ok:
            report["errors"].append(
                f"estimated {fit.memory.total_gb:.0f} GB needed but the GPU has {vram_gb:.0f} GB; options: " + "; ".join(fit.suggestions)
            )
    if micro is None:
        micro = fit.micro_batch if fit else 1
    if accum is None:
        accum = max(1, math.ceil(effective / (int(micro) * max(num_gpus, 1))))

    epochs_default = _default(g.epochs, 2)
    if not image and objective == "sft" and num_train and num_train < 300:
        epochs_default = max(epochs_default, 3)
    try:
        optim = OptimSettings(
            learning_rate=float(overrides.pop("learning_rate", _default(g.learning_rate, 2e-4))),
            epochs=float(overrides.pop("epochs", epochs_default)),
            max_steps=overrides.pop("max_steps", int(_default(g.max_steps, 1500)) if image else None),
            micro_batch_size=int(micro),
            grad_accum=int(accum),
            optimizer=optimizer,
            scheduler=overrides.pop("scheduler", g.default_scheduler or "cosine"),
            warmup_ratio=float(overrides.pop("warmup_ratio", _default(g.warmup_ratio, 0.05))),
            weight_decay=float(overrides.pop("weight_decay", _default(g.weight_decay, 0.01))),
            max_grad_norm=float(overrides.pop("max_grad_norm", _default(g.max_grad_norm, 1.0))),
        )
        lora = None
        if method in ("lora", "qlora"):
            lora = LoraSettings(
                rank=rank,
                alpha=alpha,
                dropout=float(overrides.pop("lora_dropout", _default(g.dropout, 0.0))),
                targets=lora_targets,
                use_rslora=bool(overrides.pop("use_rslora", False)),
                use_dora=bool(overrides.pop("use_dora", False)),
                train_experts=bool(overrides.pop("train_experts", False)),
                train_embeddings=bool(overrides.pop("train_embeddings", False)),
                init=overrides.pop("lora_init", "default"),
                variant=overrides.pop("lora_variant", "lora"),
                loraplus_lr_ratio=overrides.pop("loraplus_lr_ratio", None),
                quant=overrides.pop("qlora_quant", "nf4"),
            )
        dpo = None
        if objective in ("dpo", "kto", "orpo", "rm"):  # the `dpo` slot carries the preference beta for all of them
            dpo = DPOSettings(
                beta=float(overrides.pop("beta", _default(g.beta, 0.1))),
                label_smoothing=float(overrides.pop("label_smoothing", 0.0)),
                sft_weight=float(overrides.pop("sft_weight", 0.0)),
            )
        grpo = None
        if objective == "grpo":
            grpo = GrpoSettings(
                rollouts=int(overrides.pop("rollouts", 4)),
                kl_beta=float(overrides.pop("kl_beta", 0.04)),
                max_samples=int(overrides.pop("max_samples", 10000)),
                reward_preset=overrides.pop("reward_preset", "binary"),
                format_floor=float(overrides.pop("format_floor", 0.1)),
                format_regex=overrides.pop("format_regex", None),
            )
        image_settings = None
        if image:
            image_settings = ImageSettings(
                resolution=seq_len,
                caption_dropout=float(overrides.pop("caption_dropout", _default(g.caption_dropout, 0.05))),
                trigger_word=overrides.pop("trigger_word", None),
                sample_prompts=list(overrides.pop("sample_prompts", [])),
                sample_every=overrides.pop("sample_every", None),
                sample_steps=int(overrides.pop("sample_steps", 30)),
            )
        runtime = RuntimeSettings(
            precision=precision,
            compile=bool(overrides.pop("compile", False)),
            compile_mode=overrides.pop("compile_mode", None),
            backend=overrides.pop("backend", "auto"),
            gradient_checkpointing=bool(overrides.pop("gradient_checkpointing", bool(model.profile.loading.get("gradient_checkpointing", True)))),
            seed=int(overrides.pop("seed", 42)),
            num_gpus=num_gpus,
            fsdp=overrides.pop("fsdp", None),
            liger=bool(overrides.pop("liger", False)),
            auto_batch_size=bool(overrides.pop("auto_batch_size", False)),
            best_checkpoint=bool(overrides.pop("best_checkpoint", False)),
            early_stop_patience=int(overrides.pop("early_stop_patience", 0) or 0),
            packing=packing,
            activation_offload=bool(overrides.pop("activation_offload", False)),
            rope_scaling=overrides.pop("rope_scaling", None),
            context_parallel=int(overrides.pop("context_parallel", 1)),
            moe_aux_loss=overrides.pop("moe_aux_loss", None),
            preference_loss=overrides.pop("preference_loss", "dpo"),
            grpo_loss=overrides.pop("grpo_loss", "grpo"),
            attn_implementation=overrides.pop("attn_implementation", None),
            logging_steps=int(overrides.pop("logging_steps", 5)),
            num_workers=int(overrides.pop("num_workers", 0)),
            eval_steps=overrides.pop("eval_steps", None),
            save_steps=overrides.pop("save_steps", None),
            save_total_limit=int(overrides.pop("save_total_limit", 2)),
            chunked_ce=bool(overrides.pop("chunked_ce", False)),
            deterministic=bool(overrides.pop("deterministic", False)),
            preview=bool(overrides.pop("preview", False)),
        )
        data = DataConfig(
            train=train_path,
            eval=eval_path,
            num_train=num_train,
            num_eval=num_eval,
            max_seq_len=seq_len if not image else 0,
            overflow=overrides.pop("overflow", "drop"),
            reasoning=overrides.pop("reasoning", "auto"),
        )
        if overrides:
            report["errors"].append(f"unknown settings: {', '.join(sorted(overrides))}")

        job = TrainJob(
            job_id=make_job_id(project),
            project=project,
            base_model=model.id,
            family=model.family,
            modality=model.modality,
            objective=objective,  # type: ignore[arg-type]
            method=method,  # type: ignore[arg-type]
            init_from=InitFrom(**init_from) if init_from else None,
            stage=stage,
            data=data,
            lora=lora,
            dpo=dpo,
            grpo=grpo,
            optim=optim,
            runtime=runtime,
            image=image_settings,
            expert_override=expert_override,
            model_profile=snapshot(model),
        )
    except ValidationError as exc:
        report["errors"].append(_format_validation_error(exc))
        if not _allow_fallback:
            raise ValueError("could not build a valid job: " + "; ".join(report["errors"])) from exc
        fallback, _ = build_job(
            model=model, project=project, method=method, objective=objective, init_from=init_from, stage=stage,
            train_path=train_path, eval_path=eval_path, num_train=num_train, num_eval=num_eval,
            vram_gb=vram_gb, num_gpus=num_gpus, bf16=bf16, p95_tokens=p95_tokens, overrides={}, expert_override=expert_override,
            _allow_fallback=False,
        )
        return fallback, report
    errors, warnings = validate_job(job, model)
    report["errors"].extend(errors)
    report["warnings"].extend(warnings)
    steps = total_steps(job)
    report["steps"] = steps
    if not image and steps < 10:
        report["warnings"].append(f"only {steps} optimizer steps: add more data or epochs for a noticeable effect")
    if not image and objective == "sft" and num_train and num_train < 50:
        report["warnings"].append("fewer than 50 examples: the model will mostly memorise them; aim for a few hundred")
    if objective == "dpo" and num_train and num_train < 100:
        report["warnings"].append("fewer than 100 preference pairs: DPO effects will be small or noisy; a few hundred to a few thousand work better")
    if objective == "dpo" and model.variant.kind == "base" and not init_from:
        report["warnings"].append("DPO on a raw base model rarely works well: run SFT first and start DPO from it (init_from)")
    if objective == "cpt" and not image:
        report["notes"] = ["CPT packs documents into full-length sequences; steps are estimated from token counts"]
    return job, report
