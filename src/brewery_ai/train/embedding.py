"""Embedding / classifier fine-tuning (roadmap P4.2).

Contrastive (InfoNCE / MultipleNegativesRanking) training over ETF ``embedding`` triplets:
pool the encoder's last hidden state into one vector per text and fine-tune with a peft LoRA
adapter. ``run_embedding_training`` is implemented and verified end-to-end - a tiny Qwen3
backbone on CPU (slow CI test) and real ``Qwen/Qwen3-Embedding-0.6B`` weights on a GPU.
``run_embedding_job`` is the runner entry point for ``modality: embedding`` jobs (``brewery train``).
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

DEFAULT_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
DEFAULT_TEMPERATURE = 0.05


def pool_embeddings(last_hidden: torch.Tensor, attention_mask: torch.Tensor, pooling: str = "last") -> torch.Tensor:
    """Pool a ``[B, T, H]`` transformer output into a ``[B, H]`` embedding.

    ``mean`` averages the real (unmasked) tokens; ``last`` takes each sequence's final real
    token (the decoder-only / causal-LM embedding convention). Pure torch, so unit-tested.
    """
    if last_hidden.dim() != 3:
        raise ValueError(f"expected [B, T, H], got {tuple(last_hidden.shape)}")
    if last_hidden.shape[0] != attention_mask.shape[0]:
        raise ValueError("attention_mask batch size must match last_hidden")
    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    if pooling == "last":
        lengths = (attention_mask.sum(dim=1) - 1).clamp(min=0)
        rows = torch.arange(last_hidden.shape[0], device=last_hidden.device)
        return last_hidden[rows, lengths]
    raise ValueError(f"unknown pooling {pooling!r} (use 'mean' or 'last')")


def contrastive_step(model: Any, tokenizer: Any, batch: list[dict[str, str]], *, pooling: str = "last", temperature: float = DEFAULT_TEMPERATURE, normalize: bool = True, max_len: int | None = None) -> torch.Tensor:
    """Encode a batch of ETF ``embedding`` records (anchor/positive[/negative]) and return the InfoNCE loss.

    Wires the tested :func:`contrastive_loss` to an encoder forward + :func:`pool_embeddings`.
    ``max_len`` bounds the tokenization (None = the tokenizer's own model max length).
    """
    from brewery_ai.train.rl_losses import contrastive_loss

    device = next(model.parameters()).device

    def enc(texts: list[str]) -> torch.Tensor:
        toks = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        emb = pool_embeddings(model(**toks).last_hidden_state, toks["attention_mask"], pooling)
        return torch.nn.functional.normalize(emb, dim=-1) if normalize else emb

    negatives = None
    if batch and all("negative" in r for r in batch):
        negatives = enc([r["negative"] for r in batch])
    return contrastive_loss(enc([r["anchor"] for r in batch]), enc([r["positive"] for r in batch]), negatives, temperature)


def run_embedding_training(
    model_id: str,
    dataset_path: str,
    out_dir: str,
    *,
    pooling: str = "last",
    temperature: float = DEFAULT_TEMPERATURE,
    epochs: float = 1,
    lr: float = 2e-4,
    batch_size: int = 8,
    max_len: int = 512,
    lora_rank: int = 16,
    normalize: bool = True,
    device: str | None = None,
    seed: int = 42,
    progress: Callable[[int, int, float], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    save_steps: int | None = None,
    save_total_limit: int | None = 2,
    run_dir: str | Path | None = None,
    start_step: int = 0,
    resume_from: str | Path | None = None,
    max_steps: int | None = None,
    version_profile: str | None = None,
    version_base: str | None = None,
    base_model_id: str | None = None,
) -> dict[str, Any]:
    """Fine-tune an embedding adapter with an exact, resumable custom loop."""
    import hashlib

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer, get_scheduler

    from brewery_ai.etf.io import read_records
    from brewery_ai.etf.schema import record_kind
    from brewery_ai.models.registry import find_model
    from brewery_ai.train.checkpoint import (
        checkpoint_complete,
        load_model_checkpoint,
        load_training_state,
        prune_checkpoints,
    )

    recs = [r for r in read_records(dataset_path) if record_kind(r) == "embedding"]
    if not recs:
        raise ValueError(f"{dataset_path}: no ETF 'embedding' records (anchor/positive[/negative]) found")
    dataset_sha256 = hashlib.sha256(json.dumps(recs, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")).hexdigest()
    resume_path = Path(resume_from) if resume_from is not None else None
    resume_state: dict[str, Any] = {}
    sampler_state: dict[str, Any] | None = None
    if resume_path is not None:
        if not checkpoint_complete(resume_path, require_training_state=True):
            raise FileNotFoundError(f"embedding checkpoint is incomplete or lacks exact-resume state: {resume_path}")
        resume_state = json.loads((resume_path / "trainer_state.json").read_text(encoding="utf-8"))
        saved_step = int(resume_state["global_step"])
        if start_step and saved_step != int(start_step):
            raise ValueError(f"resume step mismatch: requested {start_step}, checkpoint has {saved_step}")
        start_step = saved_step
        if resume_state.get("dataset_sha256") != dataset_sha256:
            raise ValueError("cannot resume embedding training with a different dataset")
        sampler_state = resume_state.get("sampler")
        if not isinstance(sampler_state, dict) or not {"order", "next_offset", "seen"}.issubset(sampler_state):
            raise ValueError("embedding checkpoint lacks the exact sampler cursor")
    elif int(start_step) > 0:
        raise ValueError("start_step requires resume_from so optimizer and sampler state are restored")

    info = find_model(base_model_id or model_id)
    targets = list(info.lora_targets("default")) if info is not None else list(DEFAULT_LORA_TARGETS)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
    eff = min(max(1, batch_size), len(recs))
    visits = planned_visits(len(recs), epochs, eff, max_steps)
    planned = max(1, math.ceil(visits / eff))
    run_config = {
        "model_id": str(model_id),
        "pooling": pooling,
        "temperature": float(temperature),
        "epochs": float(epochs),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "max_len": int(max_len),
        "lora_rank": int(lora_rank),
        "normalize": bool(normalize),
        "max_steps": max_steps,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "target_modules": sorted(str(target) for target in targets),
        "planned_steps": planned,
        "visits": visits,
    }
    if resume_path is not None:
        saved_config = resume_state.get("run_config")
        if not isinstance(saved_config, dict) or saved_config != run_config:
            raise ValueError("cannot resume embedding training with a different run configuration")

    from brewery_ai.train import model as tmodel

    extra = tmodel.load_extra_kwargs(info)
    tok = AutoTokenizer.from_pretrained(model_id, token=tmodel.hf_token(), **extra)
    model = get_peft_model(
        AutoModel.from_pretrained(model_id, dtype=dtype, token=tmodel.hf_token(), **extra),
        LoraConfig(r=lora_rank, lora_alpha=max(1, lora_rank * 2), target_modules=targets, lora_dropout=0.0),
    ).to(device=device, dtype=dtype)
    model.train()
    if resume_path is not None:
        load_model_checkpoint(model, resume_path)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    scheduler = get_scheduler("constant", opt, num_warmup_steps=0, num_training_steps=planned)
    if resume_path is not None:
        load_training_state(resume_path, opt, scheduler)

    losses: list[float] = []
    order = list(range(len(recs)))
    next_offset = 0
    resume_pending = False
    start_step = max(0, int(start_step))
    if sampler_state is not None:
        order = [int(j) for j in sampler_state["order"]]
        if sorted(order) != list(range(len(recs))):
            raise ValueError("embedding checkpoint contains an invalid sampler order")
        next_offset = int(sampler_state["next_offset"])
        seen = int(sampler_state["seen"])
        if next_offset < 0 or next_offset > len(order) or next_offset % eff or seen < 0 or seen % eff:
            raise ValueError("embedding checkpoint contains an invalid sampler position")
        if seen != start_step * eff:
            raise ValueError("embedding checkpoint sampler position does not match its global step")
        resume_pending = True
    else:
        seen = start_step * eff
    save_every = save_steps if save_steps is not None else max(25, planned // 4)
    stopped = False
    finished = False
    last_saved_step = start_step

    while seen < visits and not finished and not stopped:
        if not resume_pending:
            random.shuffle(order)
            next_offset = 0
        else:
            resume_pending = False
        for i in range(next_offset, len(order) - eff + 1, eff):
            if should_stop is not None and should_stop():
                stopped = True
                break
            if seen + eff > visits:
                finished = True  # whole batches only: never train past the planned visits
                break
            batch = [recs[j] for j in order[i : i + eff]]
            loss = contrastive_step(model, tok, batch, pooling=pooling, temperature=temperature, normalize=normalize, max_len=max_len)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            scheduler.step()
            losses.append(round(float(loss.item()), 5))
            seen += len(batch)
            next_offset = i + eff
            current_step = start_step + len(losses)
            if progress is not None:
                progress(current_step, planned, losses[-1])
            if run_dir is not None and save_every and current_step % save_every == 0:
                _save_embedding_checkpoint(
                    model, tok, Path(run_dir), current_step, optimizer=opt, scheduler=scheduler,
                    sampler={"order": order, "next_offset": next_offset, "seen": seen},
                    dataset_sha256=dataset_sha256, run_config=run_config,
                    version_profile=version_profile, version_base=version_base,
                )
                prune_checkpoints(run_dir, save_total_limit)
                last_saved_step = current_step
            if seen >= visits:
                break

    current_step = start_step + len(losses)
    if stopped and run_dir is not None and current_step > last_saved_step:
        _save_embedding_checkpoint(
            model, tok, Path(run_dir), current_step, optimizer=opt, scheduler=scheduler,
            sampler={"order": order, "next_offset": next_offset, "seen": seen},
            dataset_sha256=dataset_sha256, run_config=run_config,
            version_profile=version_profile, version_base=version_base,
        )
        prune_checkpoints(run_dir, save_total_limit)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))  # adapter_config.json + adapter_model.safetensors
    tok.save_pretrained(str(out))  # stage chaining / export fallback needs the tokenizer next to the adapter
    (out / "embedding_config.json").write_text(
        json.dumps(
            {
                "model_id": model_id,
                "pooling": pooling,
                "normalize": normalize,
                "temperature": temperature,
                "lora_rank": lora_rank,
                "target_modules": targets,
                "samples": len(recs),
                "epochs": epochs,
                "steps": len(losses),
                "loss": losses,
                "dtype": str(dtype).replace("torch.", ""),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"adapter_dir": str(out), "samples": len(recs), "steps": len(losses), "loss": losses, "stopped": stopped}

def planned_visits(n_records: int, epochs: float, eff: int, max_steps: int | None = None) -> int:
    """Sample visits for the run: epochs worth of records, capped by optim.max_steps when set."""
    visits = max(1, int(round(n_records * epochs)))
    if max_steps:
        visits = min(visits, max(1, int(max_steps)) * eff)
    return visits


def _save_embedding_checkpoint(
    model: Any,
    tok: Any,
    run_dir: Path,
    step: int,
    *,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    sampler: dict[str, Any] | None = None,
    dataset_sha256: str | None = None,
    run_config: dict[str, Any] | None = None,
    version_profile: str | None = None,
    version_base: str | None = None,
) -> None:
    """Atomically save the adapter and the exact custom-loop resume state."""
    from brewery_ai.train.checkpoint import config_fingerprint, save_custom_checkpoint

    save_custom_checkpoint(
        model, tok, run_dir, step, optimizer=optimizer, scheduler=scheduler,
        sampler=sampler, extra_state={"dataset_sha256": dataset_sha256, "run_config": run_config},
        version_profile=version_profile, version_base=version_base,
        config_hash=config_fingerprint(run_config) if run_config is not None else None,
    )


def run_embedding_job(job: Any, run_dir: Path, status: Any, resume: bool = False) -> dict[str, Any]:
    """Runner entry point for ``modality: embedding`` jobs (``brewery train`` / the agent start_training).

    Reads the ETF ``embedding`` triplets from the job data.train (relative to the run folder), takes
    the hyperparameters from the job (LoRA rank, learning rate, epochs, per-device effective batch,
    max_seq_len) and the pooling / normalize defaults from the model profile, trains with
    :func:`run_embedding_training`, and saves the adapter plus ``embedding_config.json`` into
    ``run_dir/final``. Every optimizer step goes to ``metrics.jsonl`` and ``status.json`` like any
    other run, and ``results.json`` carries the final metrics. With ``runtime.save_steps`` the
    adapter is also saved to ``run_dir/checkpoints/checkpoint-<step>, and ``resume`` continues
    from the newest one.
    """
    from brewery_ai.etf.io import read_records
    from brewery_ai.etf.schema import record_kind
    from brewery_ai.paths import resolve_data_file
    from brewery_ai.train.runner import latest_checkpoint, resolve_start, stop_requested

    run_dir = Path(run_dir)
    info = job.resolved_model()
    dataset = resolve_data_file(job, run_dir)
    if dataset is None:
        raise FileNotFoundError(f"embedding dataset not found: {job.data.train}")
    records = [r for r in read_records(dataset) if record_kind(r) == "embedding"]
    if not records:
        raise ValueError(f"{dataset}: no ETF embedding records (anchor/positive[/negative]) found")

    loading = info.profile.loading or {}
    pooling = str(loading.get("pooling", "last"))
    normalize = bool(loading.get("normalize", True))
    rank = int(job.lora.rank) if job.lora is not None else 16
    batch_size = max(1, int(job.optim.micro_batch_size) * int(job.optim.grad_accum))
    max_len = int(job.data.max_seq_len or 512)
    epochs = float(job.optim.epochs)
    planned = max(1, math.ceil(len(records) * epochs / min(batch_size, len(records))))
    if job.optim.max_steps:
        planned = min(planned, int(job.optim.max_steps))
    start_source = resolve_start(job, run_dir, info, status)

    status.set(state="preparing", message=f"embedding training: {len(records)} triplets on {info.variant.label}", objective=job.objective, step=0, max_steps=planned)

    def on_step(step: int, total_steps: int, loss: float) -> None:
        epoch = round(step / max(total_steps, 1) * epochs, 4)
        status.log_metrics({"step": step, "max_steps": total_steps, "loss": round(float(loss), 6), "epoch": epoch})
        status.set(state="training", step=step, max_steps=total_steps, loss=round(float(loss), 5))

    ckpt = latest_checkpoint(run_dir, require_training_state=True) if resume else None
    start_step = 0
    if ckpt:
        # The checkpoint loader validates the cursor and restores model/optimizer/RNG state;
        # a missing or malformed marker must not silently become a fresh run.
        state = json.loads((Path(ckpt) / "trainer_state.json").read_text(encoding="utf-8"))
        start_step = int(state["global_step"])
        status.set(message=f"resuming embedding training from step {start_step}")
        if start_step > 0:
            from brewery_ai.train.metrics import _truncate_metrics_after

            _truncate_metrics_after(status, start_step)

    result = run_embedding_training(
        start_source or info.id,
        str(dataset),
        str(run_dir / "final"),
        pooling=pooling,
        temperature=DEFAULT_TEMPERATURE,
        epochs=epochs,
        lr=float(job.optim.learning_rate),
        batch_size=batch_size,
        max_len=max_len,
        lora_rank=rank,
        normalize=normalize,
        seed=int(job.runtime.seed),
        progress=on_step,
        should_stop=lambda: stop_requested(run_dir),
        save_steps=job.runtime.save_steps,
        save_total_limit=job.runtime.save_total_limit,
        run_dir=run_dir,
        start_step=start_step,
        resume_from=ckpt,
        max_steps=job.optim.max_steps,
        version_profile=job.family,
        version_base=job.base_model,
        base_model_id=info.id,
    )
    losses = [float(x) for x in (result.get("loss") or [])]
    stopped = bool(result.get("stopped"))
    metrics: dict[str, Any] = {"embedding_samples": int(result.get("samples", len(records))), "embedding_steps": int(result.get("steps", len(losses)))}
    if losses:
        metrics["embedding_loss"] = round(losses[-1], 5)
    status.set(state="saving", message="saving the embedding adapter")
    results = {
        "objective": "embedding",
        "metrics": metrics,
        "data": {"train": len(records)},
        "stopped_early": stopped,
        "adapter_dir": str(result.get("adapter_dir", run_dir / "final")),
    }
    from brewery_ai.paths import atomic_write_text

    atomic_write_text(run_dir / "results.json", json.dumps(results, indent=1, default=str))
    return {"metrics": metrics, "stopped": stopped}
