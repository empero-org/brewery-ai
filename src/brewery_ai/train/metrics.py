"""Live training metrics: per-log-step rows in metrics.jsonl plus derived telemetry.

MetricsCallback (a TrainerCallback added to every trainer) takes the numbers the trainer
logs (loss, learning rate, grad norm, eval loss), adds what only the job knows -
tokens per second, elapsed time, estimated time left, progress, peak GPU memory -
and writes one JSON line per log step through the StatusWriter. brewery watch and the
gallery read those rows to draw the live loss curve.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("brewery.metrics")

METRICS_FILE = "metrics.jsonl"
LOG_KEYS = ("loss", "eval_loss", "learning_rate", "grad_norm", "rewards/accuracy", "rewards/margin", "eval_rewards/accuracy")


def read_metrics(run_dir: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Rows of metrics.jsonl in order (a partially written last line is skipped)."""
    path = Path(run_dir) / METRICS_FILE
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        return []
    return rows[-limit:] if limit else rows


def loss_curve(rows: list[dict[str, Any]], key: str = "loss") -> list[tuple[int, float]]:
    """(step, value) pairs for the curve of key (finite numbers only)."""
    out: list[tuple[int, float]] = []
    for row in rows:
        value = row.get(key)
        step = row.get("step")
        if isinstance(value, (int, float)) and isinstance(step, (int, float)) and math.isfinite(value):
            out.append((int(step), float(value)))
    return out


def tokens_per_second(tokens_per_step: int, seconds_per_step: float) -> float | None:
    """Throughput in tokens/s (None when either side is unknown)."""
    if seconds_per_step <= 0 or tokens_per_step <= 0:
        return None
    return round(tokens_per_step / seconds_per_step, 1)


def progress(step: int, max_steps: int, elapsed_s: float) -> dict[str, float]:
    """Fraction of the run done and the seconds left at the current pace."""
    if max_steps <= 0:
        return {"fraction": 0.0, "eta_s": 0.0}
    fraction = min(max(step / max_steps, 0.0), 1.0)
    if step <= 0 or elapsed_s <= 0:
        return {"fraction": round(fraction, 4), "eta_s": 0.0}
    return {"fraction": round(fraction, 4), "eta_s": round(elapsed_s / step * max(max_steps - step, 0), 1)}


def peak_vram_gb() -> float:
    """Highest CUDA memory allocated in this process, in GB (0.0 without CUDA)."""
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except Exception:  # noqa: BLE001 - telemetry must never stop training
        pass
    return 0.0


def build_record(step: int, max_steps: int, epoch: float, logs: dict[str, Any], elapsed_s: float, steps_done: int, tokens_per_step: int = 0) -> dict[str, Any]:
    """One metrics.jsonl row: the trainer numbers plus derived throughput and progress."""
    record: dict[str, Any] = {
        "time": round(time.time(), 3),
        "step": int(step),
        "max_steps": int(max_steps),
        "epoch": round(float(epoch or 0.0), 4),
        "elapsed_s": round(float(elapsed_s), 1),
    }
    for key in LOG_KEYS:
        value = logs.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            record[key.replace("/", "_")] = round(float(value), 6)
    if steps_done > 0 and tokens_per_step > 0:
        tps = tokens_per_second(tokens_per_step, elapsed_s / steps_done)
        if tps is not None:
            record["tokens_per_s"] = tps
    vram = peak_vram_gb()
    if vram > 0:
        record["vram_gb"] = vram
    record.update(progress(step, max_steps, elapsed_s))
    return record


def _truncate_metrics_after(status: Any, step: int) -> None:
    """Drop metrics rows past the checkpoint a resumed run restarts from (they are re-run)."""
    run_dir = getattr(status, "run_dir", None)
    if run_dir is None:
        return
    path = Path(run_dir) / METRICS_FILE
    if not path.exists():
        return
    rows = [r for r in read_metrics(run_dir) if isinstance(r.get("step"), (int, float)) and r["step"] <= step]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_metrics_callback(status: Any, *, tokens_per_step: int = 0, max_steps_hint: int = 0):
    """TrainerCallback that writes one metrics.jsonl row per log step and updates status."""
    from transformers import TrainerCallback

    class MetricsCallback(TrainerCallback):
        def __init__(self):
            self.t0 = time.time()
            self.tokens_per_step = int(tokens_per_step)
            self.start_step = 0
            self._seen: float | None = None
            self._seen_step: int | None = None
            self._last_real: int | None = None
            self._last_step: int | None = None

        def on_train_begin(self, args, state, control, **kw):
            self.t0 = time.time()
            self.start_step = int(state.global_step or 0)
            if self.start_step > 0:
                _truncate_metrics_after(status, self.start_step)
            run_dir = getattr(status, "run_dir", None)
            rows = read_metrics(run_dir) if run_dir is not None else []
            last = rows[-1].get("step") if rows else None
            self._last_step = int(last) if isinstance(last, (int, float)) else None

        def _real_tokens_per_step(self, state, step: int) -> int:
            "Tokens per optimizer step from the trainer's own token counter (the padded nominal figure when absent)."
            seen = getattr(state, "num_input_tokens_seen", None)
            if not isinstance(seen, (int, float)) or seen <= 0:
                return self.tokens_per_step
            if self._seen is None or self._seen_step is None:
                self._seen, self._seen_step = float(seen), step
                return self.tokens_per_step
            d_steps = step - self._seen_step
            d_seen = float(seen) - self._seen
            self._seen, self._seen_step = float(seen), step
            if d_steps > 0 and d_seen > 0:
                self._last_real = max(1, int(d_seen / d_steps))
            # a log event that closes the run repeats the last step: keep the last real figure
            return self._last_real if self._last_real is not None else self.tokens_per_step

        def on_log(self, args, state, control, logs=None, **kw):
            step = int(state.global_step or 0)
            max_steps = int(state.max_steps or max_steps_hint or 0)
            elapsed = max(time.time() - self.t0, 1e-6)
            steps_done = max(step - self.start_step, 0)
            per_step = self._real_tokens_per_step(state, step)
            record = build_record(step, max_steps, float(state.epoch or 0.0), dict(logs or {}), elapsed, steps_done, per_step)
            if per_step != self.tokens_per_step and steps_done > 0:
                nominal = tokens_per_second(self.tokens_per_step, elapsed / steps_done)
                if nominal is not None:
                    record["tokens_per_s_nominal"] = nominal
            if status is None:
                return
            # the trainer's train-end log event repeats the last step with no new numbers:
            # skip the duplicate row (it also repeated the checkpoint step after a resume)
            if "loss" not in record and "eval_loss" not in record and self._last_step == step:
                return
            try:
                status.log_metrics(record)
                self._last_step = step
                summary = {k: record[k] for k in ("step", "max_steps", "epoch", "elapsed_s", "fraction", "eta_s", "loss", "eval_loss", "tokens_per_s", "tokens_per_s_nominal", "vram_gb", "grad_norm", "learning_rate") if k in record}
                status.set(**summary)
            except Exception as exc:  # noqa: BLE001 - telemetry must never stop training
                log.debug("could not record metrics: %s", exc)

    return MetricsCallback()
