"""Worker entry point: ``brewery train <run_dir>/job.yaml``.

Runs one training job to completion, keeping ``status.json`` up to date so
the control plane (possibly on another machine) can follow along. A SIGTERM
saves a checkpoint and stops cleanly.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import logging
import math
import os
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from safetensors import SafetensorError

from brewery_ai.hardware.kernels import LOW_PRECISION, allocator_env
from brewery_ai.train.checkpoint import (
    add_checkpoint_entry,
    get_current_version,
    set_current_version,
    version_for_checkpoint,
)
from brewery_ai.train.checkpoint import checkpoint_complete as _checkpoint_complete_impl
from brewery_ai.train.checkpoint import latest_checkpoint as _latest_checkpoint_impl
from brewery_ai.train.config import TrainJob, compile_hint_for_job, missing_profile_packages, total_steps, validate_job
from brewery_ai.train.status import STOP_FILE, StatusWriter, classify_error, process_rank

log = logging.getLogger("brewery.train")
_STOP = {"requested": False}


def _on_sigterm(signum, frame):  # pragma: no cover - signal handler
    _STOP["requested"] = True


def stop_requested(run_dir: Path | None = None) -> bool:
    """True once a stop was asked for by SIGTERM or the run's STOP file."""
    if not _STOP["requested"] and run_dir is not None and (run_dir / STOP_FILE).exists():
        _STOP["requested"] = True
    return _STOP["requested"]


def all_ranks_agree(flag: bool) -> bool:
    """With several GPUs every process must stop at the same step, or the others wait forever."""
    try:
        import torch
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            t = torch.tensor([1.0 if flag else 0.0], device="cuda" if torch.cuda.is_available() else "cpu")
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            return bool(t.item() > 0)
    except Exception:  # pragma: no cover - best effort
        pass
    return flag


def usable_optimizer(name: str, status: StatusWriter | None = None) -> str:
    """Fall back to plain AdamW when the optimizer needs a package that is not installed."""
    if name.startswith("schedule_free"):
        try:
            import schedulefree  # noqa: F401
        except Exception:
            log.warning("schedulefree is not available; using adamw_torch_fused instead of %s", name)
            if status is not None:
                status.set(warning=f"schedulefree missing: used adamw_torch_fused instead of {name}")
            return "adamw_torch_fused"
        return name
    if "8bit" not in name and "bnb" not in name and "lion" not in name:
        return name
    try:
        import bitsandbytes  # noqa: F401
    except Exception:
        log.warning("bitsandbytes is not available; using adamw_torch instead of %s", name)
        if status is not None:
            status.set(warning=f"bitsandbytes missing: used adamw_torch instead of {name} (needs more GPU memory)")
        return "adamw_torch"
    return name


def _checkpoint_complete(path: Path, *, require_training_state: bool = False) -> bool:
    return _checkpoint_complete_impl(path, require_training_state=require_training_state)


def latest_checkpoint(run_dir: Path, *, require_training_state: bool = False) -> str | None:
    return _latest_checkpoint_impl(run_dir, require_training_state=require_training_state)


# Re-exported: the guard is shared with every objective trainer (see compile_safe).
from brewery_ai.train.compile_safe import adapter_is_empty, make_compile_safe_trainer_class  # noqa: E402


def ensure_shard_index(ckpt: Path) -> None:
    """A compiled model is not a PreTrainedModel, so transformers loads it through
    load_sharded_checkpoint, which needs an index file a single-file PEFT checkpoint lacks."""
    safe = Path(ckpt) / "adapter_model.safetensors"
    index = Path(ckpt) / "model.safetensors.index.json"
    if not safe.exists() or index.exists():
        return
    from safetensors import safe_open

    with safe_open(str(safe), framework="pt") as fh:
        keys = list(fh.keys())
    index.write_text(
        json.dumps({"metadata": {"total_size": safe.stat().st_size}, "weight_map": {k: safe.name for k in keys}}),
        encoding="utf-8",
    )


def training_arguments(job: TrainJob, run_dir: Path, precision: str, n_train: int, has_eval: bool):
    """Build ``TrainingArguments`` for whichever transformers version is installed."""
    from transformers import TrainingArguments

    fields = {f.name for f in dataclasses.fields(TrainingArguments)}
    # the trainer counts the tokens it really processes (state.num_input_tokens_seen) only when asked;
    # the metrics callback turns that into a real tokens/s. Without it the counter stays 0 and the
    # callback reports the padded nominal figure. transformers 5 takes a mode string, 4.x a bool.
    counter = next((f for f in dataclasses.fields(TrainingArguments) if f.name == "include_num_input_tokens_seen"), None)
    token_counter = ("non_padding" if isinstance(counter.default, str) else True) if counter is not None else None
    steps = total_steps(job)
    log_every = max(1, min(job.runtime.logging_steps, max(steps // 20, 1)))
    eval_every = job.runtime.eval_steps or max(10, steps // 8)

    save_every = job.runtime.save_steps or max(25, steps // 4)
    best = bool(getattr(job.runtime, "best_checkpoint", False))
    if has_eval and best and eval_every > 0:
        # transformers requires save_steps to be a multiple of eval_steps when loading the best model
        save_every = eval_every * max(1, -(-save_every // eval_every))
    warmup = job.optim.warmup_ratio
    if warmup < 1 and steps >= 10 and steps * warmup < 3:
        log.warning("warmup_ratio %.3f over %d steps leaves fewer than 3 warmup steps; raising to 3", warmup, steps)
        warmup = 3 / steps
    kw: dict[str, Any] = {
        "output_dir": str(run_dir / "checkpoints"),
        "per_device_train_batch_size": job.optim.micro_batch_size,
        "per_device_eval_batch_size": job.optim.micro_batch_size,
        "gradient_accumulation_steps": job.optim.grad_accum,
        "learning_rate": job.optim.learning_rate,
        "num_train_epochs": job.optim.epochs,
        "max_steps": job.optim.max_steps or -1,
        "lr_scheduler_type": job.optim.scheduler,
        "weight_decay": job.optim.weight_decay,
        "max_grad_norm": job.optim.max_grad_norm,
        "optim": job.optim.optimizer,
        "logging_steps": log_every,
        "logging_first_step": True,
        "save_strategy": "steps",
        "save_steps": save_every,
        "save_total_limit": job.runtime.save_total_limit,
        "seed": job.runtime.seed,
        "bf16": precision == "bf16" or precision in LOW_PRECISION,
        "fp16": precision == "fp16",
        "gradient_checkpointing": job.runtime.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": job.runtime.num_workers,
        "dataloader_pin_memory": True,
        "disable_tqdm": True,
        "ddp_find_unused_parameters": False,
    }
    if "warmup_ratio" in fields:
        kw["warmup_ratio"] = warmup
    else:  # transformers >= 5.15: a float below 1 means "ratio"
        kw["warmup_steps"] = warmup if warmup < 1 else int(warmup)
    if has_eval:
        kw["eval_strategy" if "eval_strategy" in fields else "evaluation_strategy"] = "steps"
        kw["eval_steps"] = eval_every
        if best and "load_best_model_at_end" in fields:
            kw["load_best_model_at_end"] = True
        if (best or int(getattr(job.runtime, "early_stop_patience", 0) or 0) > 0) and "metric_for_best_model" in fields:
            # EarlyStoppingCallback asserts metric_for_best_model is set even when the best
            # checkpoint is not reloaded at the end (best_checkpoint off)
            kw["metric_for_best_model"] = "eval_loss"
            kw["greater_is_better"] = False
    if job.optim.micro_batch_size > 1:
        if "train_sampling_strategy" in fields:
            kw["train_sampling_strategy"] = "group_by_length"
        elif "group_by_length" in fields:
            kw["group_by_length"] = True
    if "use_cpu" in fields:
        import torch

        # CPU-only machines need use_cpu for *any* precision: since
        # transformers 4.49 TrainingArguments rejects bf16 without a bf16-capable
        # GPU unless use_cpu=True (fp16 was already rejected before). On a real
        # GPU box this is False and nothing changes.
        kw["use_cpu"] = not torch.cuda.is_available() and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if job.runtime.fsdp and "fsdp" in fields:
        kw["fsdp"] = job.runtime.fsdp
    if job.runtime.context_parallel > 1:
        if "context_parallel_size" in fields:
            kw["context_parallel_size"] = job.runtime.context_parallel
        else:
            log.warning("this transformers build has no context_parallel_size; ignoring context_parallel=%d", job.runtime.context_parallel)
    if token_counter is not None:
        kw["include_num_input_tokens_seen"] = token_counter
    return TrainingArguments(**{k: v for k, v in kw.items() if k in fields})


def make_status_callback(status: StatusWriter, max_steps_hint: int):
    from transformers import TrainerCallback

    class StatusCallback(TrainerCallback):
        def __init__(self):
            self.t0 = time.time()

        def on_train_begin(self, args, state, control, **kw):
            status.set(state="training", step=state.global_step, max_steps=state.max_steps or max_steps_hint)
            self.t0 = time.time()
            self.start_step = state.global_step


        def on_log(self, args, state, control, logs=None, **kw):
            loss = (logs or {}).get("loss")
            if isinstance(loss, float) and (math.isnan(loss) or math.isinf(loss)):
                status.fail("loss became NaN", classify_error("nan loss")[1], kind="nan")
                control.should_training_stop = True

        def on_step_end(self, args, state, control, **kw):
            if all_ranks_agree(stop_requested(status.run_dir)):
                _STOP["requested"] = True
                control.should_save = True
                control.should_training_stop = True

        def on_save(self, args, state, control, **kw):
            status.set(last_checkpoint_step=state.global_step)

    return StatusCallback()


def make_checkpoint_ledger_callback(run_dir: Path, job: TrainJob):
    """Record standard Trainer checkpoints in the version ledger."""
    from transformers import TrainerCallback

    class CheckpointLedgerCallback(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            step = int(state.global_step)
            checkpoint = f"checkpoint-{step}"
            if not (Path(args.output_dir) / checkpoint).is_dir():
                return
            try:
                version = version_for_checkpoint(run_dir, job.family, job.base_model, checkpoint)
                add_checkpoint_entry(run_dir, version, step, checkpoint=checkpoint, status="running")
                if get_current_version(run_dir) is None:
                    set_current_version(run_dir, version)
            except Exception as exc:  # version bookkeeping must not abort training
                log.warning("could not record checkpoint version for %s: %s", checkpoint, exc)

    return CheckpointLedgerCallback()


def training_callbacks(job: TrainJob, status: StatusWriter, steps: int, has_eval: bool = False) -> list[Any]:
    """Callbacks every trainer gets: status/stop handling, live metrics and early stopping."""
    from brewery_ai.train import metrics

    tokens_per_step = max(1, job.optim.micro_batch_size) * max(1, job.optim.grad_accum) * max(1, job.data.max_seq_len) * max(1, job.runtime.num_gpus)
    callbacks = [make_status_callback(status, steps), metrics.make_metrics_callback(status, tokens_per_step=tokens_per_step, max_steps_hint=steps)]
    if getattr(job, "family", None) and getattr(job, "base_model", None) and getattr(status, "run_dir", None) is not None:
        callbacks.append(make_checkpoint_ledger_callback(status.run_dir, job))
    patience = int(getattr(job.runtime, "early_stop_patience", 0) or 0)
    if has_eval and patience > 0:
        from transformers import EarlyStoppingCallback

        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))
    return callbacks


def resolve_start(job: TrainJob, run_dir: Path, info: Any, status: StatusWriter | None = None) -> str | None:
    """Folder to load weights from when this stage continues an earlier one (None = the base model).

    Adapter stages are merged into their own starting weights first; the merged
    model is cached in ``<previous run>/merged`` so later stages can reuse it.
    """
    if job.init_from is None:
        return None
    run_dir = Path(run_dir).resolve()  # callers may pass "." (the worker runs inside the run folder)
    prev_dir = run_dir.parent / job.init_from.job_id
    prev_job_path = prev_dir / "job.yaml"
    if not (prev_dir / "final").is_dir() or not prev_job_path.exists():
        raise RuntimeError(f"stage {job.init_from.job_id} has no finished model in {prev_dir}")
    prev = TrainJob.load(prev_job_path)
    if prev.method == "full":
        return str(prev_dir / "final")
    merged = prev_dir / "merged"
    if (merged / "config.json").exists():
        return str(merged)
    if process_rank() != 0:  # with several GPUs only the main process merges; the others wait for it
        deadline = time.monotonic() + 1800
        while not (merged / "config.json").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for stage {prev.job_id} to finish merging into {merged}")
            time.sleep(5)
        return str(merged)
    if status is not None:
        status.set(state="preparing", message=f"merging stage {prev.job_id} into its base model")
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    from brewery_ai.train import model as tmodel

    base_source = resolve_start(prev, prev_dir, info, status)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and tmodel.device_info()["bf16"]) or info.profile.loading.get("bf16_required") else torch.float32
    model_cls: Any = AutoModel if prev.modality == "embedding" else AutoModelForCausalLM
    base = model_cls.from_pretrained(base_source or info.id, dtype=dtype, token=tmodel.hf_token(), device_map="auto" if torch.cuda.is_available() else None, **tmodel.load_extra_kwargs(info))
    prev_adapter = prev_dir / "final" / "adapter_model.safetensors"
    if adapter_is_empty(prev_adapter):
        raise RuntimeError(
            f"stage {prev.job_id} saved an empty adapter ({prev_adapter.stat().st_size} bytes); "
            "its training was never persisted, so continuing from it would silently start from the base model"
        )
    merged_model = PeftModel.from_pretrained(base, prev_dir / "final").merge_and_unload()
    tmp = prev_dir / "merged.tmp"
    shutil.rmtree(tmp, ignore_errors=True)  # leftovers of an interrupted merge
    merged_model.save_pretrained(tmp)
    AutoTokenizer.from_pretrained(prev_dir / "final", token=tmodel.hf_token(), **tmodel.load_extra_kwargs(info)).save_pretrained(tmp)
    shutil.rmtree(merged, ignore_errors=True)
    tmp.rename(merged)
    del merged_model, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return str(merged)


def distributed_strategy(method: str, params_b: float, num_gpus: int, is_moe: bool = False) -> str:
    """Which multi-GPU strategy to use: none (single GPU), ddp, or fsdp (FSDP2 sharding).

    DDP replicates the model on every GPU, so it is fine while a copy fits comfortably; past
    ~7B parameters (or for full fine-tunes) shard the parameters and optimizer state with
    FSDP2 instead. QLoRA keeps the base in 4-bit, which FSDP cannot shard, so it stays DDP.
    """
    if num_gpus < 2:
        return "none"
    if method == "qlora":
        return "ddp"
    if method == "full" or params_b.__ge__(7.0) or is_moe:
        return "fsdp"
    return "ddp"


COMPILE_MIN_TOKENS_PER_STEP = 1000  # below this torch.compile is slower than eager (measured on a GB10)


def compile_tokens_per_step(job: Any, items: list[Any]) -> float | None:
    """Mean tokens per optimizer step (micro batch x mean sample tokens), or None without items.

    torch.compile pays off only when a step is big enough to amortise the graph overhead:
    measured on a GB10, 610 tok/s compiled at micro 8 x 55-token rows (440 tokens/step) vs
    3261 without compile; 3972 vs 3233 at micro 32 (1760 tokens/step).
    """
    if not items:
        return None
    return job.optim.micro_batch_size * (sum(getattr(s, "num_tokens", 0) for s in items) / len(items))


def compile_enabled(runtime: Any) -> bool:
    '''torch.compile is CUDA-only for training: skip it with a warning on MPS.'''
    import torch

    wanted = bool(runtime.compile) or os.environ.get("BREWERY_TORCH_COMPILE") == "1"
    if not wanted:
        return False
    if not torch.cuda.is_available() and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        log.warning("torch.compile is not supported on MPS yet; training without it")
        return False
    return True


def _warn_if_memory_exceeds_device(job: TrainJob, info: Any, run_dir: Any = None) -> None:
    """Warn when the estimated peak memory is larger than the GPU's memory.

    A unified-memory box (GB10, Mac) has no separate VRAM: an oversized job OOMs the host
    and the kernel kills the worker before it can record an error.
    """
    try:
        import torch

        from brewery_ai.hardware.estimate import estimate_memory, shape_for_job

        if not torch.cuda.is_available():
            return
        total = torch.cuda.get_device_properties(0).total_memory / 1024.0 ** 3
        est = estimate_memory(info, shape_for_job(job, run_dir)).total_gb
        if est > total:
            log.warning("estimated peak memory %.1f GB exceeds this GPU's %.0f GB; reduce micro_batch_size or keep gradient_checkpointing on", est, total)
    except Exception:  # noqa: BLE001 - a hint must never stop the run
        pass


def packing_allowed(requested: bool, attn: str) -> bool:
    """Packing only works with a flash-attention backend: sdpa would leak across packed samples."""
    if not requested:
        return False
    if attn.startswith("flash_attention"):
        return True
    log.warning("packing needs a flash-attention backend (this run uses %s); keeping padded batches", attn)
    return False


def normalize_window_loss(loss: Any, labels: Any, num_items_in_batch: Any) -> Any:
    """Scale a hand-rolled mean loss to the stock trainer's gradient-accumulation
    normalisation.

    transformers only divides by the accumulation steps when the model does not accept loss
    kwargs; when it does, the model is expected to return sum(item losses) / items in the
    window.  A loss built from raw logits is a per-micro-batch mean, so multiply it by
    items in this micro-batch / items in the window.
    """

    if num_items_in_batch is None:
        return loss
    n = (labels[..., 1:] != -100).sum()
    return loss * (n / num_items_in_batch)


def trainer_class_for(chunked: bool, liger: bool, base: type, chunked_cls: type) -> type:
    """Pick the trainer: liger fused linear CE replaces the chunked CE trainer when it is on."""
    return chunked_cls if (chunked and not liger) else base



def _probe_features(items: list[Any]) -> list[Any]:
    """Turn rendered training items into the dicts the objective's collator expects.

    SFT/CPT/GRPO items are ``Sample`` objects; DPO/ORPO/RM items are ``PreferencePair`` objects
    and KTO items are ``(Sample, good)`` tuples. The collators only take dicts (as the dataset
    ``__getitem__`` returns), so passing the raw objects raised TypeError and silently disabled
    ``auto_batch_size`` for those objectives.
    """
    out: list[Any] = []
    for s in items:
        if hasattr(s, "input_ids"):
            out.append({"input_ids": s.input_ids, "labels": s.labels})
        elif hasattr(s, "chosen_ids"):
            out.append({
                "chosen_input_ids": s.chosen_ids,
                "chosen_labels": s.chosen_labels,
                "rejected_input_ids": s.rejected_ids,
                "rejected_labels": s.rejected_labels,
            })
        elif isinstance(s, tuple) and len(s) == 2 and hasattr(s[0], "input_ids"):
            out.append({"input_ids": s[0].input_ids, "labels": s[0].labels, "kto_label": 1.0 if s[1] else 0.0})
        else:
            out.append(s)
    return out


def apply_auto_batch(job: Any, args: Any, model: Any, collator: Any, items: list[Any], status: Any, callbacks: list[Any] | None = None) -> dict[str, Any] | None:
    """Use the auto batch-size probe (``runtime.auto_batch_size``) to pick the batch that fits.

    Does nothing when the job did not ask for it, or on machines without CUDA. The effective
    batch (micro batch x gradient accumulation) stays what the job asked for: the fitted micro
    batch is capped at it, so a big probe can only remove accumulation steps, never change the
    effective batch. The job batch
    fields and the metrics callback ``tokens_per_step`` are updated to the fitted batch, so
    tokens/s is measured against what actually runs. Returns the change for ``results.json``
    (None when nothing was probed).
    """
    if not getattr(job.runtime, "auto_batch_size", False):
        return None
    from brewery_ai.train import autobatch

    configured = max(1, job.optim.micro_batch_size)
    effective = configured * max(1, job.optim.grad_accum)
    status.set(state="preparing", message="probing the largest batch size that fits")
    features = _probe_features(items)
    # Cap the probe at the job's effective batch: a micro batch larger than that (e.g. 64 for
    # an effective 8) would change the training dynamics the job asked for, while the log line
    # claimed the effective batch stayed 8. Found by a real 12 GB GPU run.
    fitted = autobatch.auto_batch_size(model, collator, features, configured, max_batch=min(autobatch.MAX_BATCH, effective))
    if fitted is None:
        return None
    fitted = max(1, min(int(fitted), effective))
    args.per_device_train_batch_size = fitted
    args.per_device_eval_batch_size = fitted
    args.gradient_accumulation_steps = autobatch.grad_accum_for(effective, fitted)
    job.optim.micro_batch_size = fitted
    job.optim.grad_accum = args.gradient_accumulation_steps
    seq = max(1, int(getattr(getattr(job, "data", None), "max_seq_len", 0) or 1))
    tokens_per_step = fitted * args.gradient_accumulation_steps * seq * max(1, int(getattr(job.runtime, "num_gpus", 1) or 1))
    for cb in callbacks or []:
        if hasattr(cb, "tokens_per_step"):
            cb.tokens_per_step = tokens_per_step
    actual = fitted * args.gradient_accumulation_steps
    note = f"auto batch size: {fitted} (configured {configured}), gradient accumulation {args.gradient_accumulation_steps} keeps the effective batch at {actual}"
    log.info(note)
    status.set(message=note)
    return {"configured_micro_batch": configured, "micro_batch_size": fitted, "grad_accum": args.gradient_accumulation_steps, "effective_batch": actual}


def _cap_items(items: list[Any], limit: int | None) -> list[Any]:
    """Honour ``data.num_train`` / ``data.num_eval``: use at most ``limit`` rendered samples."""
    if limit and 0 < limit < len(items):
        return items[:limit]
    return items


def _apply_determinism(job: TrainJob) -> None:
    """Make the kernels bitwise-reproducible when ``runtime.deterministic`` is on."""
    if not job.runtime.deterministic:
        return
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


def _report_failure(exc: BaseException, text: str) -> tuple[str, str]:
    """Print a plain message for a known user-level failure, or the traceback for an unknown one."""
    kind, hint = classify_error(text)
    if kind == "error":
        print(text, file=sys.stderr, flush=True)
    else:
        # a known user-level failure (OOM, auth, disk, ...): a plain message and the hint,
        # not a full PyTorch traceback in the log
        print(f"error: {type(exc).__name__}: {exc}", flush=True)
        print(f"hint: {hint}", flush=True)
    return kind, hint


def run_text(job: TrainJob, run_dir: Path, status: StatusWriter, resume: bool) -> dict[str, Any]:
    import torch

    from brewery_ai.train import data as tdata
    from brewery_ai.train import model as tmodel

    torch.backends.cudnn.benchmark = True  # fixed shapes: let cuDNN autotune the conv kernels

    def _chunked_cross_entropy(logits, labels, chunk: int = 8192):
        """Cross-entropy in vocab chunks: the logits stay in their dtype, the sums accumulate in fp32."""
        vocab = logits.shape[-1]
        flat_logits = logits.reshape(-1, vocab)
        flat_labels = labels.reshape(-1)
        keep = flat_labels != -100
        if not bool(keep.any()):
            return flat_logits.sum() * 0.0
        rows = flat_logits[keep]
        targets = flat_labels[keep]
        row_max = rows.max(dim=-1, keepdim=True).values.float()
        sum_exp = torch.zeros(rows.shape[0], device=rows.device, dtype=torch.float32)
        for start in range(0, vocab, chunk):
            seg = rows[:, start:start + chunk].float() - row_max
            sum_exp += seg.exp().sum(-1)
        log_denom = row_max.squeeze(-1) + sum_exp.log()
        logit_t = rows.gather(1, targets.unsqueeze(1)).squeeze(1).float()
        return (log_denom - logit_t).mean()

    # Shared with the DPO/KTO/ORPO/RM trainers so no objective can save an empty adapter.
    _CompileSafeTrainer: Any = make_compile_safe_trainer_class()

    class _ChunkedCETrainer(_CompileSafeTrainer):
        """Trainer whose loss never materialises the full fp32 logits."""

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.get("labels")
            out = model(**{k: v for k, v in inputs.items() if k != "labels"})
            loss = _chunked_cross_entropy(out.logits[..., :-1, :], labels[..., 1:])
            loss = normalize_window_loss(loss, labels, num_items_in_batch)
            return (loss, out) if return_outputs else loss

    info = job.resolved_model()
    objective = job.objective
    source = resolve_start(job, run_dir, info, status)

    status.set(state="preparing", message="loading tokenizer and rendering data", objective=objective, init_from=source)
    tok = tmodel.load_tokenizer(info, source)
    fmt = tdata.chat_format_for(info, job.data.reasoning)
    from brewery_ai.paths import resolve_data_file

    train_path = resolve_data_file(job, run_dir)
    if train_path is None:
        raise FileNotFoundError(f"training data not found: {job.data.train} (looked in {run_dir}, the project root, and the current directory)")
    train_items, counts, cached = tdata.render_cached(train_path, tok, fmt, job.data.max_seq_len, job.data.overflow, job.runtime.seed, objective, force=job.runtime.force_render)
    train_items = _cap_items(train_items, job.data.num_train)
    if cached:
        status.set(message="render cache hit - reusing the previous tokenization")
    if not train_items:
        raise RuntimeError(f"no usable samples after rendering for objective '{objective}': {json.dumps(counts)}")
    eval_items: list = []
    if job.data.eval and (run_dir / job.data.eval).exists():
        eval_items, _, _ = tdata.render_cached(run_dir / job.data.eval, tok, fmt, job.data.max_seq_len, job.data.overflow, job.runtime.seed, objective, force=job.runtime.force_render)
        eval_items = _cap_items(eval_items, job.data.num_eval)
    if not eval_items:
        ignored = [
            name for name, on in (
                ("eval_steps", job.runtime.eval_steps is not None),
                ("best_checkpoint", job.runtime.best_checkpoint),
                ("early_stop_patience", int(getattr(job.runtime, "early_stop_patience", 0) or 0) > 0),
            ) if on
        ]
        if ignored:
            log.warning("%s set but no eval data was rendered; ignoring", ", ".join(ignored))
    status.set(data=counts, num_train=len(train_items), num_eval=len(eval_items))

    precision = tmodel.resolve_precision(job.runtime.precision, info)
    status.set(state="loading_model", message=f"loading {source or info.id} ({precision})", precision=precision)
    _warn_if_memory_exceeds_device(job, info, run_dir)
    if job.runtime.activation_offload:
        log.warning("activation_offload parks saved activations on the CPU and is much slower (~10x on a GB10); use it only when memory is tight")
    if job.runtime.num_gpus > 1 and job.runtime.num_gpus > torch.cuda.device_count():
        log.warning("num_gpus is %d but only %d CUDA GPU(s) are visible; the run uses what it can see", job.runtime.num_gpus, torch.cuda.device_count())
    if job.runtime.fsdp is None and job.runtime.num_gpus > 1:
        variant = getattr(info, "variant", None)
        strategy = distributed_strategy(job.method, getattr(variant, "params_b", 0.0), job.runtime.num_gpus, bool(getattr(variant, "is_moe", False)))
        if strategy == "fsdp":
            job.runtime.fsdp = "full_shard"
        log.info("multi-GPU: %d GPUs, strategy %s", job.runtime.num_gpus, strategy)
    attn_used = tmodel.resolve_attention(job.runtime.attn_implementation, info)
    model = tmodel.load_model(info, job.method, precision, attn_used, source, quant=job.lora.quant if job.lora else "nf4")
    # Record which dtypes the loaded weights actually have (an FP8 checkpoint can run some layers
    # in bf16): this makes the effective precision auditable instead of inferred.
    try:
        dtype_counts: dict[str, int] = {}
        for p in model.parameters():
            key = str(p.dtype).replace("torch.", "")
            dtype_counts[key] = dtype_counts.get(key, 0) + 1
        status.set(model_dtypes=dtype_counts)
        log.info("loaded weight dtypes: %s", ", ".join(f"{k}={v}" for k, v in sorted(dtype_counts.items())))
    except Exception as exc:  # never fail a run over a diagnostic
        log.debug("could not summarise model dtypes: %s", exc)
    quant_used = getattr(model, "_brewery_quant", None)
    if job.method == "qlora" and job.lora and job.lora.quant == "nvfp4" and quant_used != "nvfp4":
        status.set(quant=quant_used, message=f"nvfp4 weights are not available here; using {quant_used}")
    elif quant_used:
        status.set(quant=quant_used)
    if job.runtime.rope_scaling:
        tmodel.apply_rope_scaling(model, job.runtime.rope_scaling)
        log.info("YaRN RoPE scaling x%s: context window now %d tokens", job.runtime.rope_scaling, model.config.max_position_embeddings)
    if job.runtime.moe_aux_loss is not None:
        if tmodel.configure_moe_aux_loss(model, job.runtime.moe_aux_loss):
            log.info("MoE router auxiliary loss enabled (coef %.3f)", job.runtime.moe_aux_loss)
        else:
            log.warning("moe_aux_loss is set but this model has no router logits; ignoring it")
    chunked = job.runtime.chunked_ce or os.environ.get("BREWERY_CHUNKED_CE") == "1"
    want_liger = job.runtime.liger or os.environ.get("BREWERY_LIGER") == "1"
    liger_on = False
    if want_liger or chunked:
        if tmodel.liger_available():
            liger_on = tmodel.apply_liger(model)
        elif want_liger:
            log.warning("liger-kernel is not installed here (or there is no CUDA GPU); keeping the stock kernels")
    if job.runtime.gradient_checkpointing and not getattr(model, "supports_gradient_checkpointing", True):
        log.warning("%s does not support gradient checkpointing - continuing without it", type(model).__name__)
        job.runtime.gradient_checkpointing = False
        if job.optim.micro_batch_size > 1:
            # the build-time sizing assumed checkpointing; halve the micro-batch and double the
            # accumulation so the effective batch (and the step count) stay the same
            job.optim.micro_batch_size //= 2
            job.optim.grad_accum = max(job.optim.grad_accum, 1) * 2
            log.warning("halved micro-batch to %d (grad accum %d) to compensate for the missing gradient checkpointing", job.optim.micro_batch_size, job.optim.grad_accum)
    model.config.use_cache = False  # training never needs the KV cache; the conv path handles past_key_values=None
    fixed_tokens: list[int] = []
    if info.variant.fix_untrained_tokens and objective in ("sft", "dpo"):
        fixed_tokens = tmodel.fix_untrained_tokens(model, tok, info)
    if job.method in ("lora", "qlora"):
        torch.manual_seed(job.runtime.seed)  # LoRA A is randomly initialised; seed it so runs are reproducible
        model = tmodel.apply_lora(model, job, info, token_ids=fixed_tokens)
    elif job.runtime.gradient_checkpointing:
        model.config.use_cache = False
    use_compile = compile_enabled(job.runtime)
    if use_compile and precision == "nvfp4":
        log.warning("torch.compile with precision nvfp4 corrupts the loss (torchao QAT fake-quant in the compiled graph); training without compile")
        use_compile = False
    if use_compile:
        per_step = compile_tokens_per_step(job, train_items)
        if per_step is not None and per_step < COMPILE_MIN_TOKENS_PER_STEP:
            log.warning("torch.compile is slower than eager at ~%d tokens per step (micro batch %d); training without compile", int(per_step), job.optim.micro_batch_size)
            use_compile = False
    if use_compile:
        status.set(message="compiling the model (torch.compile)")
        # Load either adapter or full-model weights before compilation. The checkpoint
        # loader handles shards, tied weights, and the compiled module's key prefix.
        if resume:
            _ckpt = latest_checkpoint(run_dir, require_training_state=True)
            if _ckpt is not None:
                from brewery_ai.train.checkpoint import load_model_checkpoint

                load_model_checkpoint(model, Path(_ckpt))
        # Compile the model as a whole. The wrapper is an OptimizedModule, which is neither a
        # PreTrainedModel nor a PeftModel, so Trainer's own save and load paths mis-handle it:
        # _CompileSafeTrainer strips its _orig_mod prefix on save, and model/adapter weights
        # are preloaded with plain keys above on resume.
        mode = job.runtime.compile_mode or os.environ.get("BREWERY_COMPILE_MODE")
        model = torch.compile(model, mode=mode) if mode else torch.compile(model)
    trainable, total = tmodel.count_parameters(model)
    status.set(trainable_params=trainable, total_params=total)

    job.data.num_train = len(train_items)
    job.optim.optimizer = usable_optimizer(job.optim.optimizer, status)
    args = training_arguments(job, run_dir, precision, len(train_items), bool(eval_items))
    callbacks = training_callbacks(job, status, total_steps(job), has_eval=bool(eval_items))
    packing = packing_allowed(bool(job.runtime.packing), attn_used)
    collator: Any = tdata.PackedCollator() if packing else tdata.PadCollator(tok.pad_token_id)
    if use_compile:
        if not packing:
            collator = tdata.NoPadMaskCollator(collator)
    if objective == "dpo":
        from brewery_ai.train.dpo import make_dpo_trainer_class, precompute_reference

        collator = tdata.PreferenceCollator(tok.pad_token_id)
        if job.runtime.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        status.set(state="preparing", message="computing reference scores for DPO")
        ref = precompute_reference(model, tdata.PreferenceDataset(train_items), collator, max(1, job.optim.micro_batch_size), status)
        train_ds: Any = tdata.PreferenceDataset(train_items, ref)
        eval_ds: Any = None
        if eval_items:
            eval_ds = tdata.PreferenceDataset(eval_items, precompute_reference(model, tdata.PreferenceDataset(eval_items), collator, max(1, job.optim.micro_batch_size)))
        dpo = job.dpo
        trainer = make_dpo_trainer_class()(
            model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=collator, processing_class=tok,
            callbacks=callbacks, beta=dpo.beta if dpo else 0.1, label_smoothing=dpo.label_smoothing if dpo else 0.0, sft_weight=dpo.sft_weight if dpo else 0.0,
            loss_type=job.runtime.preference_loss,
        )
    elif objective == "orpo":
        from brewery_ai.train.orpo import make_orpo_trainer_class

        if job.runtime.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        collator = tdata.PreferenceCollator(tok.pad_token_id)
        trainer = make_orpo_trainer_class()(
            model=model, args=args, train_dataset=tdata.PreferenceDataset(train_items),
            eval_dataset=tdata.PreferenceDataset(eval_items) if eval_items else None, data_collator=collator, processing_class=tok,
            callbacks=callbacks, alpha=job.dpo.beta if job.dpo else 0.1,
        )
    elif objective == "kto":
        from brewery_ai.train.kto import make_kto_trainer_class, precompute_kto_reference

        if job.runtime.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        collator = tdata.KtoCollator(tok.pad_token_id)
        micro = max(1, job.optim.micro_batch_size)
        status.set(state="preparing", message="computing reference scores for KTO")
        train_ds = tdata.KtoDataset(train_items, precompute_kto_reference(model, tdata.KtoDataset(train_items), collator, micro, status))
        eval_ds = tdata.KtoDataset(eval_items, precompute_kto_reference(model, tdata.KtoDataset(eval_items), collator, micro)) if eval_items else None
        trainer = make_kto_trainer_class()(
            model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=collator, processing_class=tok,
            callbacks=callbacks, beta=job.dpo.beta if job.dpo else 0.1,
        )
    elif objective == "rm":
        from brewery_ai.train.reward import MeanPoolHead, make_reward_trainer_class

        if job.runtime.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        collator = tdata.PreferenceCollator(tok.pad_token_id)
        hidden = info.variant.hidden or getattr(model.config, "hidden_size", 4096)
        head = MeanPoolHead(hidden)
        model.value_head = head  # a submodule, so the optimizer trains it alongside the adapter
        trainer = make_reward_trainer_class(head)(
            model=model, args=args, train_dataset=tdata.PreferenceDataset(train_items),
            eval_dataset=tdata.PreferenceDataset(eval_items) if eval_items else None, data_collator=collator, processing_class=tok, callbacks=callbacks,
        )
    elif objective == "grpo":
        # GRPO generates on-policy between updates, so it runs a custom loop (grpo_train) instead
        # of an HF Trainer, then saves the model directly. Best-effort: verified on a GPU box (slow CI).
        from brewery_ai.train.grpo import grpo_reference, grpo_train
        from brewery_ai.verifiers import apply_reward_preset, verifier_from_spec

        verifier = verifier_from_spec(job.verifier)
        if verifier is None:
            raise RuntimeError("objective 'grpo' needs a verifier in the job YAML (verifier: {type: exact|format|code|callable}) to score the rollouts")
        gs = job.grpo
        if gs is not None and gs.reward_preset != "binary":
            verifier = apply_reward_preset(verifier, gs.reward_preset, format_regex=gs.format_regex, format_floor=gs.format_floor)
        ensure_loadable = getattr(verifier, "ensure_loadable", None)
        if callable(ensure_loadable):
            # A verifier that cannot be loaded would score every rollout 0.0, and a
            # constant reward makes the advantage zero: the run would "complete"
            # without learning anything. Stop before the first rollout instead.
            ensure_loadable()
        prompt_ids = [list(sample.input_ids) for sample in train_items]  # _encode_grpo yields prompt-only samples
        ckpt = latest_checkpoint(run_dir, require_training_state=True) if resume else None
        start_step = 0
        if ckpt:
            # grpo_train restores both weights and optimizer/scheduler/RNG state. Reading
            # the step here is only for status/metrics; never silently reset it to zero.
            state = json.loads((Path(ckpt) / "trainer_state.json").read_text(encoding="utf-8"))
            start_step = int(state["global_step"])
            status.set(message=f"resuming GRPO from step {start_step}")
            if start_step > 0:
                from brewery_ai.train.metrics import _truncate_metrics_after

                _truncate_metrics_after(status, start_step)
        status.set(state="preparing", message="running the GRPO sample-verify-update loop")
        ref_model, ref_is_base = grpo_reference(model, job, status)
        greport = grpo_train(
            model, tok, prompt_ids, verifier,
            rollouts=gs.rollouts if gs else 4, kl_beta=gs.kl_beta if gs else 0.0, max_samples=gs.max_samples if gs else 10000,
            max_steps=job.optim.max_steps,
            lr=job.optim.learning_rate, epochs=job.optim.epochs, status=status, rollout_log=run_dir / "rollouts.jsonl",
            loss_type=job.runtime.grpo_loss,
            should_stop=lambda: stop_requested(run_dir),
            save_steps=job.runtime.save_steps, save_total_limit=job.runtime.save_total_limit, run_dir=run_dir, start_step=start_step,
            resume_checkpoint=ckpt, scheduler_name=job.optim.scheduler, warmup_ratio=job.optim.warmup_ratio,
            weight_decay=job.optim.weight_decay, max_grad_norm=job.optim.max_grad_norm, seed=job.runtime.seed,
            ref_model=ref_model, ref_is_base=ref_is_base,
            version_profile=job.family, version_base=job.base_model,
        )
        status.set(state="saving", message="saving the GRPO model")
        final_dir = run_dir / "final"
        model.save_pretrained(str(final_dir))
        tok.save_pretrained(str(final_dir))
        stopped = _STOP["requested"] or bool(greport.get("stopped"))
        gmetrics = {"rollout_samples": greport["samples"], "grpo_steps": len(greport["steps"])}
        gmetrics.update({k: greport[k] for k in ("mean_reward", "final_loss") if k in greport})
        gmetrics.update({k: greport[k] for k in ("no_learning_signal", "no_learning_signal_reason", "groups_with_spread", "groups") if k in greport})
        results = {"objective": objective, "metrics": gmetrics, "data": counts, "stopped_early": stopped, "started_from": source}
        from brewery_ai.paths import atomic_write_text

        atomic_write_text(run_dir / "results.json", json.dumps(results, indent=1, default=str))
        if gmetrics.get("no_learning_signal"):
            # The run finished, but it learned nothing. Saying "completed" alone would hide that.
            status.set(message=f"GRPO finished without learning anything: {gmetrics.get('no_learning_signal_reason')}")
            status.set(no_learning_signal=True, no_learning_signal_reason=gmetrics.get("no_learning_signal_reason"))
        return {"metrics": results["metrics"], "stopped": stopped}
    else:
        trainer_cls = trainer_class_for(chunked, liger_on, _CompileSafeTrainer, _ChunkedCETrainer)
        trainer = trainer_cls(
            model=model,
            args=args,
            train_dataset=tdata.TokenizedDataset(train_items),
            eval_dataset=tdata.TokenizedDataset(eval_items) if eval_items else None,
            data_collator=collator,
            processing_class=tok,
            callbacks=callbacks,
        )
        trainer._offload_saved = bool(job.runtime.activation_offload)
        trainer._loraplus_lr_ratio = job.lora.loraplus_lr_ratio if job.lora else None
    auto_batch = apply_auto_batch(job, args, model, collator, train_items, status, callbacks)
    if getattr(trainer, "_train_batch_size", None) != args.per_device_train_batch_size:
        # Trainer.__init__ snapshots the micro batch before apply_auto_batch runs; sync it for the dataloader
        trainer._train_batch_size = args.per_device_train_batch_size
    checkpoint = latest_checkpoint(run_dir, require_training_state=True) if resume else None
    gc.disable()  # thousands of short-lived tensors per step: GC pauses are pure overhead here
    try:
        result = trainer.train(resume_from_checkpoint=checkpoint)
    finally:
        gc.enable()

    status.set(state="saving", message="saving the final model")
    final_dir = run_dir / "final"
    trainer.save_model(str(final_dir))  # writes on the main process only
    main_process = trainer.is_world_process_zero()
    if main_process:
        tok.save_pretrained(str(final_dir))
        if objective == "rm" and hasattr(model, "value_head"):
            torch.save(model.value_head.state_dict(), str(final_dir / "value_head.pt"))  # the scalar reward head
        try:
            from transformers import GenerationConfig

            gen = GenerationConfig(eos_token_id=tmodel.stop_token_ids(tok, info), pad_token_id=tok.pad_token_id, **info.sampling("default"), do_sample=True)
            gen.save_pretrained(str(final_dir))
        except Exception as exc:  # generation config is a nicety, never fatal
            log.warning("could not write generation_config.json: %s", exc)

    metrics = dict(result.metrics or {})
    if eval_items:
        try:
            metrics.update(trainer.evaluate())
        except Exception as exc:
            log.warning("final evaluation failed: %s", exc)
    stopped = _STOP["requested"]
    if main_process:
        results = {"objective": objective, "metrics": metrics, "data": counts, "stopped_early": stopped, "started_from": source, "repaired_tokens": fixed_tokens or None}
        if auto_batch:
            results["auto_batch"] = auto_batch
        if quant_used:
            results["quant"] = quant_used
        from brewery_ai.paths import atomic_write_text

        atomic_write_text(run_dir / "results.json", json.dumps(results, indent=1, default=str))
    return {"metrics": metrics, "stopped": stopped}


def run_chain(job_paths: list[str | Path], resume: bool = False) -> int:
    """Run stages one after another (e.g. CPT → SFT); stop at the first failure."""
    for path in job_paths:
        code = run(path, resume=resume)
        if code != 0:
            return code
        if _STOP["requested"]:
            return 0
    return 0



def _uses_mlx(job: TrainJob) -> bool:
    """Should this job run on the experimental MLX backend (Apple Silicon)? See train/mlx.py."""
    from brewery_ai.train.mlx import resolve_backend

    return resolve_backend(job) == "mlx"


def prepare_codegen_environment() -> dict[str, str]:
    """Put the environment Triton needs into ``os.environ``.

    Returns what was added. Nothing happens when the headers are installed and the
    cache is writable, which is the usual case.
    """
    from brewery_ai.codegen import prepare_codegen_env

    env = prepare_codegen_env(os.environ, allow_download=True)
    added = {k: v for k, v in env.items() if os.environ.get(k) != v}
    for key, value in added.items():
        os.environ[key] = value
    return added


def run(job_path: str | Path, resume: bool = False, overrides: dict[str, Any] | None = None) -> int:
    job_path = Path(job_path).resolve()
    run_dir = job_path.parent
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    import torch

    for key, value in allocator_env(torch.cuda.is_available()).items():
        os.environ.setdefault(key, value)
    # Triton compiles a C launcher against Python.h and writes into its cache. On a
    # machine without the headers (or with a root-owned cache) the first kernel
    # launch fails with an opaque compiler error, so the environment is prepared
    # here - the worker may be on another machine, so the launcher cannot do it.
    prepare_codegen_environment()
    signal.signal(signal.SIGTERM, _on_sigterm)
    if resume and process_rank() == 0:
        (run_dir / STOP_FILE).unlink(missing_ok=True)  # the stop that paused this run is over
    status = StatusWriter(run_dir)
    try:
        job = TrainJob.load(job_path)
        for key, value in (overrides or {}).items():
            if value is not None:  # a CLI flag wins over job.yaml; an absent flag changes nothing
                setattr(job.runtime, key, value)
        model_info = job.resolved_model()
        errors, warnings = validate_job(job, model_info)
        for warning in warnings:
            print(f"warning: {warning}", flush=True)
        for name in missing_profile_packages(model_info):
            print(f"warning: {job.base_model} needs {name} for its fast path; without it the model falls back to a slower PyTorch implementation (pip install '{name}')", flush=True)
        if errors:
            message = "invalid job: " + "; ".join(errors)
            print(message, flush=True)
            status.fail(message, classify_error(message)[1], "config")
            return 1
        if job.runtime.deterministic:
            _apply_determinism(job)
        status.set(state="preparing", job_id=job.job_id, base_model=job.base_model, method=job.method, modality=job.modality, objective=job.objective, stage=job.stage)
        hint = compile_hint_for_job(job)
        if hint:
            print(hint, flush=True)
        if job.runtime.preview and not resume:
            from brewery_ai.train.preview import run_preview

            preview = run_preview(job, run_dir, status, resume)
            print(f"preview: {preview}", flush=True)
        if job.modality == "text" and _uses_mlx(job):
            from brewery_ai.train.mlx import run_mlx_job

            outcome = run_mlx_job(job, run_dir, status, resume)
        elif job.modality == "embedding":
            from brewery_ai.train.embedding import run_embedding_job

            outcome = run_embedding_job(job, run_dir, status, resume)
        elif job.modality == "image":
            from brewery_ai.train.image import run_image

            outcome = run_image(job, run_dir, status, resume)
        else:
            outcome = run_text(job, run_dir, status, resume)
        final = {k: v for k, v in (outcome.get("metrics") or {}).items() if isinstance(v, (int, float))}
        try:
            from brewery_ai.train import telemetry

            final.update(telemetry.run_metrics(final))

            from brewery_ai.paths import resolve_data_file

            telemetry.record_calibration(job, job.resolved_model(), final, stopped=bool(outcome.get("stopped")), data_path=resolve_data_file(job, run_dir))
            final.update(telemetry.cost_metrics(final, job))
        except Exception as exc:  # telemetry must never fail a finished run
            log.debug("telemetry failed: %s", exc)
        status.set(state="stopped" if outcome.get("stopped") else "completed", final_metrics=final, finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), message="done")
        return 0
    except ValidationError as exc:
        message = f"invalid job file: {exc}"
        print(message, flush=True)
        status.fail(message, classify_error(message)[1], "config")
        return 1
    except SafetensorError as exc:
        message = f"checkpoint is corrupt: {exc}"
        print(message, flush=True)
        status.fail(message, "Delete the bad checkpoint folder or retry from an earlier one.", "error")
        return 1
    except BaseException as exc:  # noqa: BLE001 - we want every failure in status.json
        text = traceback.format_exc()
        if isinstance(exc, KeyboardInterrupt):
            status.set(state="stopped", message="interrupted")
            return 130
        kind, hint = _report_failure(exc, text)
        status.fail(f"{type(exc).__name__}: {exc}", hint, kind)
        return 1
