"""Estimator calibration harness.

``hardware/estimate.py`` is deliberately back-of-the-envelope: its memory / time numbers steer
GPU choice and autofit, but they are never checked against real runs. This module is the missing
half - a small record of what the estimator *predicted* versus what a run actually *measured*,
plus the error report that turns those pairs into a verdict ("we over-predict by X%, so autofit
is safe" / "we under-predict memory, runs OOM").

.. note::
   Filling the log with real ``measured_*`` values needs GPU runs (record peak memory with
   ``torch.cuda.max_memory_allocated`` and wall-clock per run) - that part is hardware-blocked.
   The record type, the error report and persistence here are pure and unit-tested; wiring a
   finished run to append a :class:`CalibrationSample` is the one-liner a GPU box adds.

Typical use on a machine with GPUs::

    from brewery_ai.hardware.calibration import CalibrationSample, record_sample, load_samples, calibration_report
    record_sample(CalibrationSample(
        model_id="Qwen/Qwen3-8B", objective="sft", method="lora", gpu="RTX 4090",
        predicted_mem_gb=estimate_memory(model, shape).total_gb, measured_mem_gb=observed_peak_gb,
        predicted_hours=est_h, measured_hours=observed_h,
    ), "calibration.jsonl")
    print(calibration_report(load_samples("calibration.jsonl")))
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

# v1 sized predictions on the padded max_seq_len; v2 sizes activations on the data's long rows and
# the time on the tokens the run really processed. Samples from another basis predict a different
# quantity, so factors are learned from the current basis only.
CURRENT_BASIS = "v2"


@dataclass
class CalibrationSample:
    """One predicted-vs-measured observation from a real training run."""

    model_id: str
    objective: str
    method: str
    gpu: str
    predicted_mem_gb: float
    measured_mem_gb: float
    predicted_hours: float | None = None
    measured_hours: float | None = None
    tokens: int | None = None  # training tokens, when the sample came from a sized run
    notes: str = ""
    basis: str = CURRENT_BASIS  # estimator basis the prediction was made on; older logs load as "v1"

    @property
    def mem_error_gb(self) -> float:
        return abs(self.predicted_mem_gb - self.measured_mem_gb)

    @property
    def mem_error_pct(self) -> float:
        """Absolute memory error as a percentage of what was measured."""
        return 100.0 * self.mem_error_gb / max(abs(self.measured_mem_gb), 1e-9)

    @property
    def over_predicted(self) -> bool:
        """True when we predicted *more* memory than used (safe); False when we under-predicted (OOM risk)."""
        return self.predicted_mem_gb >= self.measured_mem_gb


def calibration_report(samples: list[CalibrationSample]) -> dict[str, Any]:
    """Summarise prediction error across samples.

    Returns ``{"count": 0}`` for no samples, else mean/max/MAPE memory error, how many runs were
    over- vs under-predicted (under-predictions are the dangerous ones - they OOM), and a time
    MAE when any sample carries both predicted and measured hours.

    ``by_gpu`` breaks the samples down by the device they were measured on: the error of one
    device says little about another, and a factor must not be reused across them.
    """
    legacy = sum(1 for s in samples if s.basis != CURRENT_BASIS)
    samples = [s for s in samples if s.basis == CURRENT_BASIS]
    if not samples:
        return {"count": 0, "legacy": legacy} if legacy else {"count": 0}
    mem_errors = [s.mem_error_gb for s in samples]
    pcts = [s.mem_error_pct for s in samples]
    report: dict[str, Any] = {
        "count": len(samples),
        "mem_mae_gb": round(sum(mem_errors) / len(mem_errors), 3),
        "mem_max_err_gb": round(max(mem_errors), 3),
        "mem_mape_pct": round(sum(pcts) / len(pcts), 2),
        "over_predicted": sum(1 for s in samples if s.over_predicted),
        "under_predicted": sum(1 for s in samples if not s.over_predicted),
    }
    by_gpu: dict[str, dict[str, Any]] = {}
    for device in sorted({s.gpu for s in samples}):
        subset = [s for s in samples if s.gpu == device]
        by_gpu[device] = {
            "count": len(subset),
            "mem_mae_gb": round(sum(s.mem_error_gb for s in subset) / len(subset), 3),
            "mem_mape_pct": round(sum(s.mem_error_pct for s in subset) / len(subset), 2),
            "under_predicted": sum(1 for s in subset if not s.over_predicted),
        }
    report["by_gpu"] = by_gpu
    if legacy:
        report["legacy"] = legacy
    timed = [s for s in samples if s.predicted_hours is not None and s.measured_hours is not None]
    if timed:
        errs = [abs(s.predicted_hours - s.measured_hours) for s in timed if s.predicted_hours is not None and s.measured_hours is not None]
        report["time_count"] = len(timed)
        report["time_mae_hours"] = round(sum(errs) / len(errs), 3)
    return report


def record_sample(sample: CalibrationSample, path: str | Path) -> None:
    """Append one sample to a JSONL calibration log (creating the file / parent dirs as needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(sample)) + "\n")


def load_samples(path: str | Path) -> list[CalibrationSample]:
    """Read calibration samples back from a JSONL log (blank lines skipped; missing file -> [])."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            row = json.loads(line)
            row.setdefault("basis", "v1")  # samples written before the data-sized estimator
            known = {f.name for f in fields(CalibrationSample)}
            out.append(CalibrationSample(**{k: v for k, v in row.items() if k in known}))
    return out



def record_run(model_id: str, objective: str, method: str, gpu_key: str, model: Any, shape: Any, measured_mem_gb: float, measured_hours: float | None = None, tokens: int | None = None, path: str | Path | None = None, gpu: Any | None = None) -> CalibrationSample | None:
    """Append the predicted-vs-measured sample of a finished run to the calibration log.

    Skipped (returns None) when nothing was measured. The default log lives next to the other
    Brewery config files, so every finished run feeds the next estimate.
    """
    if not measured_mem_gb or measured_mem_gb <= 0:
        return None
    from brewery_ai.hardware.estimate import estimate_hours, estimate_memory
    from brewery_ai.hardware.gpus import BY_KEY
    from brewery_ai.paths import config_dir

    predicted_mem = estimate_memory(model, shape).total_gb
    resolved = gpu if gpu is not None else BY_KEY.get(gpu_key)  # a generic stand-in for uncatalogued GPUs
    predicted_hours = estimate_hours(model, shape, float(tokens), resolved)[0] if (resolved is not None and tokens) else None
    sample = CalibrationSample(
        model_id=model_id,
        objective=objective,
        method=method,
        gpu=gpu_key,
        predicted_mem_gb=round(float(predicted_mem), 2),
        measured_mem_gb=round(float(measured_mem_gb), 2),
        predicted_hours=predicted_hours,
        measured_hours=measured_hours,
        tokens=tokens,
    )
    record_sample(sample, path if path is not None else (config_dir() / "calibration.jsonl"))
    return sample


def calibration_path() -> Path:
    """Default location of the calibration log (next to settings and benchmarks)."""
    from brewery_ai.paths import config_dir

    return config_dir() / "calibration.jsonl"


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) - 2 * mid else (ordered[mid - 1] + ordered[mid]) / 2.0


def _device_matches(sample_gpu: str, wanted_gpu: str | None) -> bool:
    """Does a sample measured on ``sample_gpu`` say anything about ``wanted_gpu``?

    A calibration factor is a property of the *device*: a Spark is ~10x slower per
    token than the estimator assumes, so its time factor would inflate an H100
    estimate (and the price) by the same amount.

    Samples recorded before Brewery knew the device key are ``"unknown"``. They stay
    usable for an unknown device - that is the box that wrote them - but they must
    not be applied to a device we *can* name.
    """
    if wanted_gpu is None:
        return True  # nothing to scope by: the caller has no device
    if sample_gpu == wanted_gpu:
        return True
    if sample_gpu == "unknown":
        return wanted_gpu == "unknown"
    return False


def calibration_factors(
    samples: list[CalibrationSample],
    *,
    model_id: str | None = None,
    objective: str | None = None,
    method: str | None = None,
    gpu: str | None = None,
) -> dict[str, Any]:
    """Median measured/predicted multipliers from real runs, preferring the closest match.

    Tries the same model + objective + method first, then the same model, then every sample.
    Memory and time are adjusted separately; the time factor stays 1.0 when no timed sample
    matches. Returns count 0 and factor 1.0 when there is nothing to learn from.

    ``gpu`` scopes the factors to one device: a factor measured on one GPU says little
    about another, so a sample from a different device is not used at all. Without it the
    old behaviour applies (every sample is a candidate).
    """
    samples = [s for s in samples if s.basis == CURRENT_BASIS]  # another basis predicts a different quantity
    if gpu is not None:
        samples = [s for s in samples if _device_matches(s.gpu, gpu)]
    if not samples:
        return {"count": 0, "mem_factor": 1.0, "time_factor": 1.0, "matched": "none", "gpu": gpu}

    def same_model(s: CalibrationSample) -> bool:
        return bool(model_id) and s.model_id.lower() == str(model_id).lower()

    tiers: list[tuple[str, list[CalibrationSample]]] = []
    if model_id:
        tiers.append(("model+objective+method", [s for s in samples if same_model(s) and s.objective == objective and s.method == method]))
        tiers.append(("model+method", [s for s in samples if same_model(s) and s.method == method]))
        tiers.append(("model", [s for s in samples if same_model(s)]))
    tiers.append(("all", list(samples)))
    for label, subset in tiers:
        usable = [s for s in subset if s.predicted_mem_gb > 0 and s.measured_mem_gb > 0]
        if not usable:
            continue
        mem_factor = _median([s.measured_mem_gb / s.predicted_mem_gb for s in usable])
        timed = [s for s in usable if s.predicted_hours and s.predicted_hours > 0 and s.measured_hours and s.measured_hours > 0]
        ratios = [s.measured_hours / s.predicted_hours for s in timed if s.predicted_hours and s.measured_hours]
        time_factor = _median(ratios) if ratios else 1.0
        return {
            "count": len(usable),
            "matched": label,
            "mem_factor": round(mem_factor, 4),
            "time_factor": round(time_factor, 4),
            "time_count": len(timed),
            "gpu": gpu,
            "gpu_samples": sorted({s.gpu for s in usable}),
        }
    return {"count": 0, "mem_factor": 1.0, "time_factor": 1.0, "matched": "none", "gpu": gpu}
