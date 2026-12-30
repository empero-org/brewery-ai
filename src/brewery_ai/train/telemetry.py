"""Run telemetry: throughput, MFU, peak VRAM and the calibration sample for the estimator.

Telemetry must never fail a finished run, so every entry point swallows its own errors and
returns only what it could measure.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("brewery.telemetry")


def peak_vram_gb() -> float:
    """Highest CUDA memory allocated in this process, in GB (0.0 without CUDA)."""
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except Exception:
        pass
    return 0.0


def current_gpu_key() -> str | None:
    """Catalog key of the CUDA device in this process (None when there is none or it is unknown)."""
    try:
        import torch

        if torch.cuda.is_available():
            from brewery_ai.hardware.gpus import identify

            gpu = identify(torch.cuda.get_device_name(0))
            return gpu.key if gpu else None
    except Exception:
        pass
    return None


def cost_metrics(metrics: dict[str, Any], job: Any) -> dict[str, float]:
    """Estimated dollar cost of the run from the catalog price of the GPU it ran on."""
    from brewery_ai.hardware.cost import job_cost_usd

    runtime = metrics.get("train_runtime")
    if not runtime:
        return {}
    num_gpus = getattr(getattr(job, "runtime", None), "num_gpus", 1) or 1
    cost = job_cost_usd(current_gpu_key(), float(runtime), num_gpus=num_gpus)
    return {"cost_usd": cost} if cost is not None else {}


def run_metrics(metrics: dict[str, Any], gpu_tflops: float | None = None) -> dict[str, float]:
    """tokens/s, MFU and peak VRAM from a finished Trainer result (only what can be computed)."""
    out: dict[str, float] = {}
    runtime = metrics.get("train_runtime")
    flos = metrics.get("total_flos")
    if runtime and flos:
        out["tflops_per_s"] = round(float(flos) / float(runtime) / 1e12, 3)
        if gpu_tflops:
            out["mfu"] = round(float(flos) / float(runtime) / (float(gpu_tflops) * 1e12), 4)
    if metrics.get("train_samples_per_second") is not None:
        out["samples_per_s"] = round(float(metrics["train_samples_per_second"]), 3)
    vram = peak_vram_gb()
    if vram > 0:
        out["peak_vram_gb"] = round(vram, 2)
    return out


def current_gpu_generic() -> Any | None:
    "Stand-in GPU (name + total memory) for a device the catalog does not know, so time can be predicted."
    try:
        import torch

        if torch.cuda.is_available():
            from brewery_ai.hardware.gpus import generic

            return generic(torch.cuda.get_device_properties(0).total_memory / 1024.0 ** 3, name=torch.cuda.get_device_name(0))
    except Exception:  # noqa: BLE001 - telemetry must never stop training
        return None
    return None


def record_calibration(job: Any, info: Any, metrics: dict[str, Any], path: Any = None, *, stopped: bool = False, data_path: Any = None) -> Any:
    """Append the predicted-vs-measured sample of a finished run (None when nothing was measured).

    The time sample is recorded only for runs that reached their planned end (a stopped run's wall
    time is not a throughput measurement) and is computed for the tokens the run really processed:
    the trainer's own non-padding count when it has one, else the dataset's tokens per sample.
    The memory prediction is sized on the data like `brewery estimate`.
    """
    from brewery_ai.hardware.calibration import record_run
    from brewery_ai.hardware.estimate import estimate_sample_tokens, job_shape


    vram = peak_vram_gb()
    if vram <= 0:
        return None
    gpu_key = current_gpu_key() or "unknown"
    shape = job_shape(job)
    seq = job.data.max_seq_len or 1024
    per_sample = None
    if data_path is not None:
        stats = estimate_sample_tokens(data_path, seq)
        if stats:
            per_sample, p95 = stats
            shape.sample_tokens = int(p95) + 1
    runtime = metrics.get("train_runtime")
    hours = float(runtime) / 3600.0 if (runtime and not stopped) else None
    tokens = int(metrics.get("num_input_tokens_seen") or 0) or None
    if tokens is None and not stopped:
        epochs = getattr(job.optim, "epochs", 1) or 1
        tokens = int((getattr(job.data, "num_train", 0) or 0) * (per_sample or seq) * epochs) or None
    gpu = current_gpu_generic() if gpu_key == "unknown" else None
    return record_run(job.base_model, job.objective, job.method, gpu_key, info, shape, vram, hours, tokens=tokens, path=path, gpu=gpu)
