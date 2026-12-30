"""Back-of-the-envelope GPU memory, time and cost estimates.

These numbers steer the agent (which GPU to rent, which method fits, what
batch size to use). They are deliberately a little pessimistic: running out of
memory an hour into a rented session is the worst outcome for a beginner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brewery_ai.hardware.gpus import CATALOG, GPU
from brewery_ai.models.schema import ResolvedModel

GB = 1024**3
CUDA_OVERHEAD_GB = 1.2
FRAGMENTATION = 1.08
# Architectures that cannot checkpoint run ~1.5x the generic no-gc activation formula
# (first measured on Quark-150M-1M-SFT: predicted 9.96 GB vs 15.22 GB peak, RTX 5070 Ti).
NO_GC_SAFETY_FACTOR = 1.5
HEADROOM = 0.92  # use at most 92% of a GPU's memory
UNIFIED_HEADROOM = 0.70  # Apple Silicon: CPU+GPU+OS share one pool, so be more conservative

OPTIMIZER_STATE_BYTES = {
    # bytes per *trainable* parameter for optimizer state
    "adamw_torch_fused": 8,
    "adamw_torch": 8,
    "adamw_8bit": 2,
    "adamw_bnb_8bit": 2,
    "paged_adamw_8bit": 2,
    "paged_adamw_32bit": 8,
    "adafactor": 1,
}


@dataclass
class TrainShape:
    method: str  # lora | qlora | full
    objective: str = "sft"
    seq_len: int = 2048  # text: tokens per sample; image: training resolution (px)
    micro_batch: int = 1
    lora_rank: int = 16
    lora_preset: str = "default"
    gradient_checkpointing: bool = True
    optimizer: str = "adamw_torch_fused"
    precision: str = "bf16"  # bf16/fp16/fp32/fp8/mxfp8/nvfp4 (low-precision formats change speed, not the memory estimate)
    context_parallel_size: int = 1  # sequence split across this many GPUs (ring attention)
    packing: bool = False  # sequence packing removes padding (needs flash attention)
    rollouts: int = 4  # GRPO group size (completions sampled per prompt); only the grpo objective uses it
    sample_tokens: int | None = None  # long rows from the data file (p95); None = every sample fills seq_len


@dataclass
class MemoryEstimate:
    total_gb: float
    breakdown: dict[str, float]
    trainable_params: int
    notes: list[str] = field(default_factory=list)
    floor_gb: float = 0.0  # a separate phase (e.g. text-encoder pre-caching) can need more than the total

    def fits(self, vram_gb: float) -> bool:
        return self.total_gb <= vram_gb * HEADROOM

    def fits_unified(self, ram_gb: float) -> bool:
        """Apple Silicon / unified-memory fit check.

        There is no discrete VRAM: the weights, activations, macOS and any other apps share
        one pool, so a larger headroom applies than on a GPU. Pass the machine's total RAM
        here instead of a VRAM figure to :meth:`fits`.
        """
        return self.total_gb <= ram_gb * UNIFIED_HEADROOM

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_gb": round(self.total_gb, 1),
            "breakdown_gb": {k: round(v, 2) for k, v in self.breakdown.items()},
            "trainable_params_m": round(self.trainable_params / 1e6, 1),
            "notes": self.notes,
        }


def apple_silicon_note(ram_gb: float) -> str:
    """Documented guidance for the Apple Silicon (MPS) path - tiny test runs only."""
    return (
        f"On Apple Silicon the {ram_gb:g} GB of RAM is unified (CPU + GPU + OS share it), so use "
        "MemoryEstimate.fits_unified() rather than fits(), and stay on LoRA/QLoRA with short sequences. "
        "Treat MPS as a tiny-test-run path (a 2B model at most); real training belongs on a CUDA GPU or a rental."
    )


# --------------------------------------------------------------------------- #
# text models
# --------------------------------------------------------------------------- #


def _dims(model: ResolvedModel) -> dict[str, float]:
    v = model.variant
    hidden = v.hidden or 4096
    heads = v.heads or max(hidden // 128, 1)
    head_dim = v.head_dim or hidden // heads
    return {
        "P": v.params_b * 1e9,
        "P_active": (v.active_params_b or v.params_b) * 1e9,
        "H": hidden,
        "L": v.layers or 32,
        "V": v.vocab or 128000,
        "I": v.expert_intermediate if v.is_moe and v.expert_intermediate else (v.intermediate or hidden * 4),
        "q": heads * head_dim,
        "kv": (v.kv_heads or heads) * head_dim,
    }


def lora_param_count(model: ResolvedModel, rank: int, preset: str = "default") -> int:
    d = _dims(model)
    try:
        targets = set(model.lora_targets(preset))
    except KeyError:
        targets = set(model.lora_targets("default"))
    H, inter, q, kv = d["H"], d["I"], d["q"], d["kv"]
    io = {
        "q_proj": H + q, "k_proj": H + kv, "v_proj": H + kv, "o_proj": q + H,
        "in_proj_qkv": H + 2 * q, "in_proj_z": H + q, "out_proj": q + H,
        "gate_proj": H + inter, "up_proj": H + inter, "down_proj": inter + H,
    }
    per_layer = sum(v for k, v in io.items() if k in targets)
    if not per_layer:  # unknown names (image models etc.): assume attention-sized projections
        per_layer = 4 * 2 * H * max(len(targets), 1) / 4
    return int(rank * per_layer * d["L"])


def _objective_factors(objective: str, rollouts: int = 4) -> tuple[float, float, float, str | None]:
    """(activation token multiplier, flops multiplier, reference-pass addend in units of active
    params, explanatory note) for a training objective.

    The estimator is back-of-the-envelope by design. ``sft``/``cpt``/``dpo`` keep the shipped
    behaviour exactly; entries for objectives not yet wired into training
    (``kto``/``orpo``/``rm``/``grpo``/``embedding``/``distill``) are conservative approximations
    to validate when those objectives land (roadmap P3/P4).
    """
    if objective == "dpo":
        return 2.0, 2.0, 2.0, None  # chosen + rejected together, plus the one-off reference pass
    if objective == "orpo":
        return 2.0, 2.0, 0.0, "ORPO trains chosen+rejected in one stage; with no reference model the pair doubles the activation peak."
    if objective == "rm":
        return 2.0, 2.0, 0.0, "A reward model runs preference pairs through a scalar value head."
    if objective == "kto":
        return 1.0, 1.0, 0.0, "KTO uses single labelled answers; reference log-probs are precomputed once, so the training peak is like SFT."
    if objective == "grpo":
        n = float(max(1, rollouts))
        return n, n, 0.0, f"GRPO samples {int(n)} rollouts per prompt for the group-relative advantage; the update batch scales with the rollouts (generation KV cache and the KL reference add on top)."
    return 1.0, 1.0, 0.0, None  # sft, cpt, embedding, distill and anything else: a single sequence


def estimate_text_memory(model: ResolvedModel, shape: TrainShape) -> MemoryEstimate:
    d = _dims(model)
    v = model.variant
    P, H, L, V = d["P"], d["H"], d["L"], d["V"]
    notes: list[str] = []
    if shape.precision == "fp8":
        notes.append("fp8 runs the matmuls in float8; weights and activations stay bf16 in memory, so the memory estimate is unchanged.")
    elif shape.precision in ("mxfp8", "nvfp4"):
        notes.append(f"{shape.precision} is quantisation-aware training: weights stay bf16 in memory and are fake-quantised each forward.")
    if shape.packing:
        notes.append("packing removes padding: about 1.2x fewer tokens processed (conservative).")
    if shape.context_parallel_size > 1:
        notes.append(f"context parallelism x{shape.context_parallel_size}: activations and logits are split across the GPUs.")
    embed = V * H * (1 if v.tied_embeddings else 2)

    if shape.method == "qlora":
        if v.is_moe:
            weights = P * 2
            notes.append("MoE experts cannot be 4-bit quantized by bitsandbytes; they stay in bf16.")
        else:
            weights = (P - embed) * 0.56 + embed * 2
    else:
        weights = P * 2

    if v.is_moe:
        notes.append("MoE: every expert sits in GPU memory while only the active parameters drive the time estimate.")
    if shape.method == "full":
        trainable = int(P)
        per_param = 2 + OPTIMIZER_STATE_BYTES.get(shape.optimizer, 8) / 2  # bf16 grads + bf16-held states
        trainable_bytes = trainable * per_param
        notes.append("Full fine-tuning keeps weights, gradients and optimizer states for every parameter.")
    else:
        trainable = lora_param_count(model, shape.lora_rank, shape.lora_preset)
        trainable_bytes = trainable * (4 + 4 + OPTIMIZER_STATE_BYTES.get(shape.optimizer, 8))

    _tmult, _fmult, _ref, _onote = _objective_factors(shape.objective, shape.rollouts)
    if _onote:
        notes.append(_onote)
    per_sample = shape.seq_len
    if shape.sample_tokens and not shape.packing:
        per_sample = max(1, min(shape.seq_len, int(shape.sample_tokens)))
        notes.append(f"activations and logits are sized for ~{per_sample}-token samples (the data file's long rows), not the {shape.seq_len}-token limit.")
    tokens = per_sample * shape.micro_batch * _tmult
    if shape.gradient_checkpointing:
        activations = tokens * H * 2 * L + tokens * (18 * H + 6 * d["I"]) * 2
    else:
        activations = tokens * L * (34 * H + 8 * d["I"])
    activations = activations / max(shape.context_parallel_size, 1)
    logits = tokens * V * 10 / max(shape.context_parallel_size, 1)  # bf16 logits + fp32 upcast + fp32 grad in the loss
    if V > 200_000:
        notes.append("Large vocabulary: the loss alone needs several GB at long sequence lengths.")

    breakdown = {
        "weights": weights / GB,
        "trainable_and_optimizer": trainable_bytes / GB,
        "activations": activations / GB,
        "logits": logits / GB,
        "cuda_overhead": CUDA_OVERHEAD_GB,
    }
    total = sum(breakdown.values()) * FRAGMENTATION
    return MemoryEstimate(total, breakdown, trainable, notes)


# --------------------------------------------------------------------------- #
# image models (diffusion transformer + cached text/latent features)
# --------------------------------------------------------------------------- #


def estimate_image_memory(model: ResolvedModel, shape: TrainShape) -> MemoryEstimate:
    v = model.variant
    P = v.params_b * 1e9
    H = v.hidden or 3072
    L = v.layers or 60
    notes = ["Text embeddings and image latents are pre-computed, so the text encoder and VAE are not in memory while training."]
    weights = P * (0.56 if shape.method == "qlora" else 2.0)
    trainable = int(shape.lora_rank * L * 12 * 2 * H)  # ~12 projections per double-stream block
    trainable_bytes = trainable * (4 + 4 + OPTIMIZER_STATE_BYTES.get(shape.optimizer, 8))
    image_tokens = (shape.seq_len // 16) ** 2
    tokens = (image_tokens + 256) * shape.micro_batch
    if shape.gradient_checkpointing:
        activations = tokens * H * 2 * L * 2 + tokens * H * 40 * 2
    else:
        activations = tokens * L * H * 60
    encoder_peak = ((v.text_encoder_params_b or 7.0) * 1e9 * 2 + (v.vae_params_b or 0.2) * 1e9 * 2) / GB + CUDA_OVERHEAD_GB
    breakdown = {
        "transformer_weights": weights / GB,
        "trainable_and_optimizer": trainable_bytes / GB,
        "activations": activations / GB,
        "cuda_overhead": CUDA_OVERHEAD_GB,
    }
    total = sum(breakdown.values()) * FRAGMENTATION
    if encoder_peak > total:
        notes.append(f"Pre-computing features briefly needs ~{encoder_peak:.0f} GB (text encoder in bf16).")
        total = encoder_peak
    return MemoryEstimate(total, breakdown, trainable, notes, floor_gb=encoder_peak)


def estimate_memory(model: ResolvedModel, shape: TrainShape) -> MemoryEstimate:
    est = estimate_image_memory(model, shape) if model.modality == "image" else estimate_text_memory(model, shape)
    if not shape.gradient_checkpointing:
        # The no-gc activation formula is generic; custom architectures (conv mixers, fused
        # attention, remote code) measured ~1.5x it. Scale the activations - not the whole
        # estimate - and say so in the notes.
        est.breakdown["activations"] = est.breakdown.get("activations", 0.0) * NO_GC_SAFETY_FACTOR
        # keep the floor: the image encoder pre-caching peak is a separate phase that is not in
        # the breakdown, and recomputing the sum alone silently dropped it
        est.total_gb = max(sum(est.breakdown.values()) * FRAGMENTATION, est.floor_gb)
        est.notes.append(f"No gradient checkpointing: activations carry a {NO_GC_SAFETY_FACTOR}x safety factor (first measured on Quark-150M-1M-SFT).")
    return est


# --------------------------------------------------------------------------- #
# throughput, time and cost
# --------------------------------------------------------------------------- #


def _mfu(gpu: GPU, method: str) -> float:
    mfu = 0.38 if gpu.consumer else 0.33
    if method == "qlora":
        mfu *= 0.55  # dequantization overhead
    if not gpu.bf16:
        mfu *= 0.6
    return mfu


PACKING_SPEEDUP = 1.2  # padding removed; conservative for mixed-length data
INTERCONNECT_SCALE = {"single": 1.0, "nvlink": 0.95, "pcie": 0.8}  # multi-GPU scaling by link type


def _precision_speed(gpu: GPU, precision: str) -> float:
    """Throughput multiplier for a low-precision training format on ``gpu``.

    fp8 runs the matmuls on the fp8 tensor cores: a conservative 1.5x bf16 on the
    architectures that have them (Ada and newer, plus CDNA3). mxfp8 and nvfp4 are
    quantisation-aware training - the compute stays bf16 and only the fake quantisation
    is added - so they get a small overhead instead of a speed-up.
    """
    if precision == "fp8":
        return 1.5 if gpu.fp8 else 1.0
    if precision in ("mxfp8", "nvfp4"):
        return 0.95
    return 1.0


def job_shape(job: Any) -> TrainShape:
    """The TrainShape a TrainJob actually runs with (micro batch, gradient checkpointing, packing, rollouts).

    `brewery estimate` and the calibration log both use this, so a prediction and a measured
    sample describe the same configuration.
    """
    seq = job.data.max_seq_len or 0
    if not seq and getattr(job, "image", None):
        seq = int(getattr(job.image, "resolution", 0) or 1024)
    grpo = getattr(job, "grpo", None)
    return TrainShape(
        method=job.method,
        objective=job.objective,
        seq_len=seq or 1024,
        micro_batch=max(1, int(getattr(job.optim, "micro_batch_size", 1) or 1)),
        lora_rank=job.lora.rank if job.lora else 16,
        gradient_checkpointing=bool(getattr(job.runtime, "gradient_checkpointing", True)),
        optimizer=job.optim.optimizer,
        precision=job.runtime.precision,
        packing=bool(getattr(job.runtime, "packing", False)),
        rollouts=grpo.rollouts if grpo is not None else 4,
    )


def shape_for_job(job: Any, job_dir: Any = None) -> TrainShape:
    """job_shape() with sample_tokens filled from the training file when it can be read.

    "brewery estimate" and the runner's pre-flight memory warning both use this, so the
    prediction and the warning describe the same shape (job_shape alone assumes every sample
    fills max_seq_len).
    """
    shape = job_shape(job)
    try:
        from brewery_ai.paths import find_project_root

        rel = getattr(job.data, "train", None)
        if not rel:
            return shape
        p = Path(rel)
        candidates = [p] if p.is_absolute() else []
        if job_dir is not None:
            candidates.append(Path(job_dir) / p)
            root = find_project_root(Path(job_dir))
            if root is not None:
                candidates.append(root / p)
        candidates.append(Path.cwd() / p)
        data_file = next((c for c in candidates if c.is_file()), None)
        if data_file is not None:
            stats = estimate_sample_tokens(data_file, shape.seq_len)
            if stats:
                shape.sample_tokens = int(stats[1]) + 1
    except Exception:  # noqa: BLE001 - a shape hint must never fail
        pass
    return shape


def estimate_sample_tokens(data_path: Any, max_seq_len: int, limit: int = 200) -> tuple[float, float] | None:
    """(mean, p95) tokens per sample from a few records of an ETF file (None when nothing could be read).

    Without this an estimate assumes every sample fills max_seq_len, which over-predicts the
    time by an order of magnitude on short-chat datasets and the activations and logits memory by
    the ratio of max_seq_len to the real sample length. The p95 stands in for the longest rows a
    length-grouped batch can hold.
    """
    def _chars(record: dict[str, Any]) -> int:
        texts = [m.get("content") for m in (record.get("messages") or []) if isinstance(m.get("content"), str)]
        for key in ("prompt", "chosen", "rejected", "completion", "text", "anchor", "positive", "negative"):
            if isinstance(record.get(key), str):
                texts.append(record[key])
        return sum(len(t) for t in texts)

    try:
        from brewery_ai.etf.io import iter_raw, iter_records

        chars: list[int] = []
        for i, record in enumerate(iter_records(data_path)):
            if i >= limit:
                break
            n = _chars(record)
            if n:
                chars.append(n)
        if not chars:
            # iter_records drops rows the trainer cannot use (e.g. a user-only message), but an
            # estimate should still size a file it can read: fall back to the raw JSON lines.
            for i, (_lineno, raw) in enumerate(iter_raw(data_path)):
                if i >= limit:
                    break
                if isinstance(raw, dict):
                    n = _chars(raw)
                    if n:
                        chars.append(n)
    except Exception:  # noqa: BLE001 - an estimate must never fail on a data file it cannot read
        return None
    if not chars:
        return None
    # ~3.5 characters per token for English-heavy chat; never more than the job's sequence limit
    lengths = sorted(min(max_seq_len, max(16.0, c / 3.5)) for c in chars)
    mean = sum(lengths) / len(lengths)
    p95 = lengths[min(len(lengths) - 1, int(round(0.95 * (len(lengths) - 1))))]
    return float(mean), float(p95)


def estimate_tokens_per_sample(data_path: Any, max_seq_len: int, limit: int = 200) -> float | None:
    """Mean tokens per sample from a few records of an ETF file (None when nothing could be read)."""
    stats = estimate_sample_tokens(data_path, max_seq_len, limit)
    return stats[0] if stats else None


def estimate_hours(model: ResolvedModel, shape: TrainShape, total_tokens: float, gpu: GPU, num_gpus: int = 1, interconnect: str | None = None) -> tuple[float, float]:
    """Training wall-clock range (hours) for ``total_tokens`` processed tokens.

    For image models ``total_tokens`` is the number of training *steps* × batch.
    """
    v = model.variant
    p_active = (v.active_params_b or v.params_b) * 1e9
    if model.modality == "image":
        per_sample_tokens = (shape.seq_len // 16) ** 2 + 256
        work_tokens = total_tokens * per_sample_tokens
    else:
        work_tokens = total_tokens
    flops_per_token = (6 if shape.method == "full" else 4) * p_active
    if shape.gradient_checkpointing:
        flops_per_token += 2 * p_active
    _tmult, _fmult, _ref, _onote = _objective_factors(shape.objective, shape.rollouts)
    flops_per_token = flops_per_token * _fmult + _ref * p_active
    speed = _precision_speed(gpu, shape.precision) * (PACKING_SPEEDUP if shape.packing else 1.0)
    scale = INTERCONNECT_SCALE.get(interconnect or "pcie", 0.8) if num_gpus > 1 else 1.0
    seconds = work_tokens * flops_per_token / (gpu.tflops * 1e12 * _mfu(gpu, shape.method) * speed * max(num_gpus, 1) * scale * max(shape.context_parallel_size, 1))
    hours = seconds / 3600
    return hours * 0.75, hours * 1.6


def fitting_gpus(model: ResolvedModel, shape: TrainShape, provider: str | None = None, rentable_only: bool = True) -> list[dict[str, Any]]:
    """Catalog GPUs that fit this job, cheapest first.

    Rental recommendations skip GPUs without bf16 (T4, V100): they train in
    fp16, which is less stable, and recent PyTorch wheels no longer support them.
    """
    est = estimate_memory(model, shape)
    rows = []
    for gpu in CATALOG:
        if not est.fits(gpu.vram_gb):
            continue
        if not gpu.bf16 and (rentable_only or model.profile.loading.get("bf16_required")):
            continue
        if rentable_only and gpu.price(provider) is None:
            continue
        price = gpu.price(provider)
        rows.append({"gpu": gpu.name, "key": gpu.key, "vram_gb": gpu.vram_gb, "usd_per_hour": price, "notes": gpu.notes})
    rows.sort(key=lambda r: (r["usd_per_hour"] is None, r["usd_per_hour"] or 0, r["vram_gb"]))
    return rows


@dataclass
class FitResult:
    ok: bool
    method: str
    micro_batch: int
    grad_accum: int
    seq_len: int
    gradient_checkpointing: bool
    memory: MemoryEstimate
    suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fits": self.ok,
            "method": self.method,
            "micro_batch": self.micro_batch,
            "grad_accum": self.grad_accum,
            "seq_len": self.seq_len,
            "gradient_checkpointing": self.gradient_checkpointing,
            "memory": self.memory.to_dict(),
            "suggestions": self.suggestions,
        }


def autofit(
    model: ResolvedModel,
    shape: TrainShape,
    vram_gb: float,
    effective_batch: int,
    num_gpus: int = 1,
) -> FitResult:
    """Pick the largest micro-batch (≤ 8) that fits, then derive gradient accumulation.

    Trial sizing honours ``shape.gradient_checkpointing``: profiles whose architecture cannot
    checkpoint declare ``loading.gradient_checkpointing: false`` so the batch is sized for the
    larger no-checkpointing activations instead of a checkpointed run that will never happen.
    """
    best: tuple[int, MemoryEstimate] | None = None
    for mb in (8, 4, 2, 1):
        if mb > effective_batch:
            continue
        trial = TrainShape(**{**shape.__dict__, "micro_batch": mb, "gradient_checkpointing": shape.gradient_checkpointing})
        est = estimate_memory(model, trial)
        if est.fits(vram_gb):
            best = (mb, est)
            break
    if best is None:
        est = estimate_memory(model, TrainShape(**{**shape.__dict__, "micro_batch": 1, "gradient_checkpointing": shape.gradient_checkpointing}))
        suggestions = []
        if shape.method == "full":
            suggestions.append("switch to LoRA (trains a small adapter instead of every weight)")
        if shape.method == "lora" and model.guidelines.qlora.allowed:
            suggestions.append("switch to QLoRA (4-bit base model)")
        if model.modality == "text" and shape.seq_len > 1024:
            suggestions.append(f"shorten max_seq_len (now {shape.seq_len})")
        if model.modality == "image" and shape.seq_len > 768:
            suggestions.append(f"train at a lower resolution (now {shape.seq_len}px)")
        suggestions.append(f"rent a GPU with at least {math.ceil(est.total_gb / HEADROOM)} GB")
        suggestions.append("pick a smaller base model")
        return FitResult(False, shape.method, 1, max(effective_batch, 1), shape.seq_len, shape.gradient_checkpointing, est, suggestions)
    mb, est = best
    accum = max(1, math.ceil(effective_batch / (mb * max(num_gpus, 1))))
    return FitResult(True, shape.method, mb, accum, shape.seq_len, shape.gradient_checkpointing, est)
