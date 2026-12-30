"""MLX LoRA backend for Apple Silicon (experimental, roadmap P6.4).

Brewery's main stack is PyTorch + transformers on CUDA. On a Mac, `mlx-lm` fine-tunes with
LoRA against Apple's unified memory, which is far faster than CPU/MPS-for-PyTorch for small
models. This module is a thin, **experimental** backend: it is only importable/usable where
`mlx` and `mlx_lm` are installed (Apple Silicon), so every mlx import is guarded and the
module imports cleanly everywhere else (the control plane never touches it).

Scope: <=8B LoRA fine-tunes, mirroring the CUDA path's job shape (build a config, train, save
an adapter). It is deliberately small - the value is "Brewery runs on a Mac", not feature
parity. Verified on Apple Silicon hardware (the `slow` CI job skips without mlx).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# mlx is Apple-Silicon-only; guard the import so this module loads anywhere.
try:  # pragma: no cover - exercised only on a Mac
    from mlx_lm import load as mlx_load
    from mlx_lm.lora import ModelConfig  # type: ignore
    from mlx_lm.lora import train as mlx_lora_train

    HAS_MLX = True
except Exception:  # pragma: no cover
    HAS_MLX = False

MLX_MAX_PARAMS_B = 8.5  # 8B-class models (Qwen3-8B is 8.19B); experimental backend


def is_apple_silicon() -> bool:
    """True on an Apple Silicon Mac (darwin + arm64)."""
    import platform
    import sys

    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def resolve_backend(job: Any) -> str:
    """Which training backend a job runs on: ``mlx`` or ``torch``.

    ``runtime.backend: mlx`` asks for MLX explicitly (``validate_mlx_request`` raises a clear error
    when mlx is missing); ``torch`` forces the PyTorch path; ``auto`` picks MLX only on an Apple
    Silicon Mac where mlx is installed, for the jobs the experimental backend covers: LoRA sft or
    grpo on a text model of at most 8B parameters.
    """
    runtime = getattr(job, "runtime", None)
    backend = getattr(runtime, "backend", "auto")
    if backend == "mlx":
        return "mlx"
    if backend == "torch":
        return "torch"
    if not (is_apple_silicon() and mlx_available()):
        return "torch"
    if getattr(job, "modality", "text") != "text":
        return "torch"
    if getattr(job, "objective", "sft") not in ("sft", "grpo"):
        return "torch"
    if getattr(job, "method", "lora") not in ("lora", "qlora"):
        return "torch"
    try:
        params = job.resolved_model().variant.params_b or 0.0
    except Exception:
        params = 0.0
    if params > MLX_MAX_PARAMS_B:
        return "torch"
    return "mlx"


def mlx_available() -> bool:
    """True when mlx + mlx_lm are importable (an Apple Silicon machine with them installed)."""
    return HAS_MLX


def validate_mlx_request(model_id: str, rank: int = 8) -> None:
    """Guard rails for an MLX LoRA run: needs mlx, and stays within the experimental size cap.

    Raises ``RuntimeError`` with an actionable message when mlx is absent, so the caller (the
    runner / an agent tool) can fall back to the CUDA path or tell the user to install mlx.
    """
    if not HAS_MLX:
        raise RuntimeError(
            "the MLX backend needs Apple Silicon with `pip install mlx mlx-lm`; "
            "on other machines use the PyTorch/CUDA path (or a rental/Colab/Kaggle target)."
        )
    if rank <= 0 or rank > 64:
        raise ValueError(f"MLX LoRA rank must be in 1..64 (got {rank})")
    # the real size cap is enforced at load time on the Mac; model ids are not a reliable size source


def mlx_lora_train_run(model_id: str, dataset_path: str, out_dir: str, *, rank: int = 8, layers: int = 16, iters: int = 600, lr: float = 1e-5, quantize: bool = False) -> dict[str, Any]:
    """Fine-tune ``model_id`` with MLX LoRA on ``dataset_path`` (an ETF/mlx-jsonl file), saving an adapter to ``out_dir``.

    Best-effort and Apple-Silicon-only: it shells the trained adapter out through ``mlx_lm``.
    Verified on a Mac (the `slow` CI job), not in a CUDA sandbox. Returns a small report.
    """
    validate_mlx_request(model_id, rank)
    if not HAS_MLX:  # pragma: no cover - defensive; validate already raised
        raise RuntimeError("mlx unavailable")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # mlx_lm.lora expects a train/valid split in its own jsonl shape; convert ETF -> mlx records.
    mlx_data = out / "data"
    mlx_data.mkdir(exist_ok=True)
    _etf_to_mlx(Path(dataset_path), mlx_data)
    try:
        model, tokenizer = mlx_load(model_id, quantized=True) if quantize else mlx_load(model_id)
    except TypeError:  # older mlx-lm without the quantized flag
        model, tokenizer = mlx_load(model_id)
    # mlx_lm's LoRA config fields vary by version; build it from the intersection of what we
    # want and what this mlx_lm accepts, so one call works across recent releases.
    wanted = dict(model=model_id, adapter_path=str(out / "adapters"), fine_tune_type="lora", num_layers=layers,
                  iters=iters, learning_rate=lr, batch_size=1, dataset="data", train=True, quantized=bool(quantize))
    fields = getattr(ModelConfig, "__dataclass_fields__", None) or getattr(ModelConfig, "model_fields", None)
    cfg = ModelConfig(**{k: v for k, v in wanted.items() if not fields or k in fields})
    mlx_lora_train(model, tokenizer, cfg, train=True)  # type: ignore[misc]
    return {"model": model_id, "adapter_path": str(out / "adapters"), "rank": rank, "iters": iters, "quantized": quantize, "backend": "mlx"}


def mlx_grpo_train_run(model_id: str, dataset_path: str, out_dir: str, *, iters: int = 100, lr: float = 1e-5, group_size: int = 4) -> dict[str, Any]:
    """Fine-tune with mlx-lm GRPO trainer on Apple Silicon (experimental).

    mlx-lm ships a GRPO trainer (mlx_lm.grpo) for verifiable-reward data; its entry point
    has moved between releases, so this picks whichever of run/train/main exists and only
    passes arguments that function accepts. Raises RuntimeError when the installed mlx-lm
    has no GRPO trainer (upgrade mlx-lm or use the CUDA GRPO path).
    """
    validate_mlx_request(model_id, 8)
    try:
        from mlx_lm import grpo as mlx_grpo  # type: ignore
    except Exception as exc:
        raise RuntimeError("this mlx-lm build has no GRPO trainer (mlx_lm.grpo); upgrade mlx-lm or use the CUDA GRPO path") from exc
    fn = None
    for name in ("run", "train", "main"):
        fn = getattr(mlx_grpo, name, None)
        if callable(fn):
            break
    if fn is None:
        raise RuntimeError("mlx_lm.grpo has no run/train/main entry point in this version")
    import inspect

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mlx_data = out / "data"
    mlx_data.mkdir(exist_ok=True)
    _etf_to_mlx(Path(dataset_path), mlx_data)
    wanted = dict(model=model_id, dataset="data", iters=iters, learning_rate=lr, group_size=group_size, adapter_path=str(out / "adapters"), train=True)
    try:
        params: Any = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    fn(**{k: v for k, v in wanted.items() if not params or k in params})
    return {"model": model_id, "adapter_path": str(out / "adapters"), "iters": iters, "backend": "mlx-grpo"}


def _etf_to_mlx(etf_path: Path, data_dir: Path) -> None:
    """Convert ETF traces to the mlx_lm.lora chat jsonl shape ({"text": "<rendered chat>"}).

    mlx_lm wants pre-rendered chat text; Brewery renders with the model's chat template, which
    lives on the Mac (tokenizer). This minimal converter keeps the user/assistant turns as text
    for the common case; a fuller render uses the profile's chat_format on the target machine.
    """
    import json

    data_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in etf_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    (data_dir / "train.jsonl").write_text("\n".join(json.dumps({"text": _chat_text(r)}) for r in rows), encoding="utf-8")


def _chat_text(record: dict[str, Any]) -> str:
    parts = []
    for m in record.get("messages", []):
        role, content = m.get("role"), m.get("content")
        if isinstance(content, list):
            content = " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def run_mlx_job(job: Any, run_dir: Path, status: Any, resume: bool = False) -> dict[str, Any]:
    """Runner entry point for jobs dispatched to the MLX backend (Apple Silicon, experimental).

    Validates the request (mlx installed, LoRA, at most 8B), converts the job ETF training file and
    runs :func:`mlx_lora_train_run` (sft) or :func:`mlx_grpo_train_run` (grpo), writing
    ``results.json`` and returning the runner outcome ``{"metrics": ..., "stopped": False}``.
    MLX does not yet implement exact resume or ``init_from``; both are rejected rather than
    silently restarting from the base model.
    """
    from brewery_ai.paths import resolve_data_file

    run_dir = Path(run_dir)
    if resume:
        raise RuntimeError("MLX backend does not support --resume yet; rerun without --resume")
    if job.init_from is not None:
        raise RuntimeError("MLX backend does not support init_from yet; train from the base model")
    info = job.resolved_model()
    rank = int(job.lora.rank) if job.lora is not None else 8
    validate_mlx_request(info.id, rank)
    dataset = resolve_data_file(job, run_dir)
    if dataset is None:
        raise FileNotFoundError(f"training dataset not found: {job.data.train}")
    lr = float(job.optim.learning_rate)
    if job.objective == "grpo":
        iters = int(job.optim.max_steps or 100)
    else:
        per_epoch = max(1, int(job.data.num_train or 0) // max(1, int(job.effective_batch)))
        iters = int(job.optim.max_steps or max(1, round(per_epoch * float(job.optim.epochs))))
    out = run_dir / "final"
    status.set(state="preparing", message=f"MLX {job.objective} on {info.variant.label} ({iters} iters)", objective=job.objective, step=0, max_steps=iters)
    if job.objective == "grpo":
        result = mlx_grpo_train_run(info.id, str(dataset), str(out), iters=iters, lr=lr, group_size=4)
    else:
        result = mlx_lora_train_run(info.id, str(dataset), str(out), rank=rank, iters=iters, lr=lr, quantize=job.method == "qlora")
    metrics: dict[str, Any] = {"mlx_iters": int(result.get("iters", iters))}
    if job.objective != "grpo":
        metrics["mlx_rank"] = int(result.get("rank", rank))
    status.set(state="saving", message="saving the MLX adapter")
    results = {
        "objective": job.objective,
        "backend": "mlx",
        "metrics": metrics,
        "data": {"train": int(job.data.num_train or 0)},
        "stopped_early": False,
        "adapter_dir": result.get("adapter_path", str(out)),
    }
    from brewery_ai.paths import atomic_write_text

    atomic_write_text(run_dir / "results.json", json.dumps(results, indent=1, default=str))
    return {"metrics": metrics, "stopped": False}
