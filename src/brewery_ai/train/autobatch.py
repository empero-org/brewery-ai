"""Find the largest per-device batch size that fits in GPU memory.

Runs one forward+backward pass per candidate on the real model, the real collator and a
slice of the real training data, then doubles (or halves) the batch size until it knows
the ceiling. The effective batch (micro batch x gradient accumulation) stays what the
job asked for: a bigger micro batch just means fewer accumulation steps.

Only CUDA devices are probed; on CPU or MPS the configured batch size is kept.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

log = logging.getLogger("brewery.autobatch")

MAX_BATCH = 64  # no point going past this on a single device
# keys model.forward takes; objective-specific collators add extras (ref_*_logps, kto_labels)
MODEL_INPUT_KEYS = ("input_ids", "attention_mask", "labels", "position_ids", "token_type_ids")


class OverMemoryBudget(RuntimeError):
    """A probe batch only fit by spilling past the device VRAM (e.g. Windows shared memory)."""

    def __init__(self, batch_size: int, needed_gb: float, budget_gb: float):
        super().__init__(f"batch size {batch_size} needs {needed_gb:.1f} GB of GPU memory, above the {budget_gb:.1f} GB VRAM budget: out of memory")


def is_oom(exc: BaseException) -> bool:
    """Whether an exception is a GPU out-of-memory error (CUDA, HIP or MPS)."""
    if type(exc).__name__ in ("OutOfMemoryError", "OverMemoryBudget"):
        return True
    return "out of memory" in str(exc).lower()


def grad_accum_for(effective: int, micro_batch: int) -> int:
    """Gradient accumulation that keeps the effective batch: ceil(effective / micro_batch)."""
    micro = max(1, int(micro_batch))
    return max(1, -(-int(effective) // micro))


def probe_batch_size(step: Callable[[int], None], start: int, max_batch: int = MAX_BATCH) -> int | None:
    """Largest batch size that ``step`` can run without running out of memory.

    Starts at ``start``: if it fits, larger sizes are tried (doubling) up to ``max_batch``;
    if it does not, smaller sizes are tried (halving) down to 1. Returns None when even a
    batch of 1 does not fit, and re-raises anything that is not an out-of-memory error.
    """
    start = max(1, int(start))
    max_batch = max(1, int(max_batch))
    try:
        step(start)
    except Exception as exc:
        if not is_oom(exc):
            raise
        size = start // 2
        while size >= 1:
            try:
                step(size)
            except Exception as inner:
                if not is_oom(inner):
                    raise
                size //= 2
                continue
            return size
        return None
    best = start
    size = start * 2
    while size <= max_batch:
        try:
            step(size)
        except Exception as exc:
            if not is_oom(exc):
                raise
            break
        best = size
        size *= 2
    return best


def auto_batch_size(model: Any, collator: Any, items: list[Any], start: int, max_batch: int = MAX_BATCH, *, vram_fraction: float = 0.9) -> int | None:
    """Probe the real model, collator and data; None when there is nothing to measure.

    Returns the batch size to use (``start`` when it already is the best that fits) or None
    when the machine has no CUDA device or there are no items to probe with. A candidate that
    needs more than ``vram_fraction`` of the device dedicated VRAM counts as too big: on
    Windows a batch can otherwise "fit" by spilling into shared system memory (far slower),
    and the next doubling runs into an out-of-memory error that can poison the CUDA context.
    """
    import torch

    if not torch.cuda.is_available() or not items:
        return None
    device = next(model.parameters()).device
    was_training = model.training
    model.train()
    try:
        budget = float(torch.cuda.get_device_properties(device).total_memory) * float(vram_fraction)
    except Exception:
        budget = 0.0
    base = float(torch.cuda.memory_allocated(device))
    measured: dict[int, float] = {}

    def step(batch_size: int) -> None:
        if measured:
            ref_batch, ref_peak = max(measured.items())
            if ref_batch > 0 and ref_peak > base and budget > 0:
                predicted = base + (ref_peak - base) * (batch_size / ref_batch)
                if predicted > budget:  # do not even allocate: an oversized attempt can spill into shared memory
                    raise OverMemoryBudget(batch_size, predicted / 2**30, budget / 2**30)
        batch = collator(list(items[:batch_size]))
        batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
        _empty_cache(torch)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            # DPO/KTO collators add reference log-probs / KTO labels that model.forward does not
            # accept: probing with the whole batch raised TypeError into the catch-all below and
            # silently disabled --auto-batch for those objectives. Feed the model only its own keys.
            loss = model(**{k: v for k, v in batch.items() if k in MODEL_INPUT_KEYS}).loss
            loss.backward()
            peak = float(torch.cuda.max_memory_allocated(device))
        finally:
            model.zero_grad(set_to_none=True)
            del batch
            _empty_cache(torch)
        measured[batch_size] = peak
        if budget > 0 and peak > budget:
            raise OverMemoryBudget(batch_size, peak / 2**30, budget / 2**30)

    try:
        return probe_batch_size(step, start, max_batch)
    except Exception as exc:  # the collator did not understand the items: keep the configured batch
        log.debug("batch-size probe aborted: %s", exc)
        return None
    finally:
        model.train(was_training)
        _empty_cache(torch)
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except Exception:  # a poisoned context must not raise from cleanup code
            pass


def _empty_cache(torch: Any) -> None:
    """Release cached blocks; never let a dead CUDA context raise from cleanup code."""
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
