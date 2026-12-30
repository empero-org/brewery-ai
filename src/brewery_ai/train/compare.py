"""brewery compare: put two runs side by side. 
 
collect_run(run_dir) reads what a finished run left behind (job.yaml, status.json, 
metrics.jsonl, eval_summary.json) and returns one flat dict of the numbers worth 
comparing; compare_table renders them as a two-column text table. 
""" 
 
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROWS = ( 
    ("method", "method"), 
    ("objective", "objective"), 
    ("model", "model"), 
    ("max_steps", "steps"), 
    ("final_loss", "final loss"), 
    ("tokens_per_s", "tokens/s"), 
    ("vram_gb", "peak VRAM (GB)"), 
    ("runtime_min", "runtime (min)"), 
    ("eval_pass_rate", "eval pass rate"), 
    ("eval_perplexity", "eval perplexity"), 
    ("eval_gate", "eval gate"), 
    ("cost_usd", "cost (USD)"), 
) 
 
 
def _read_json(path: Path) -> dict[str, Any]: 
    try: 
        data = json.loads(path.read_text(encoding="utf-8")) 
    except (OSError, ValueError): 
        return {} 
    return data if isinstance(data, dict) else {} 
 
 
def _read_job(run_dir: Path) -> dict[str, Any]: 
    job_path = run_dir / "job.yaml" 
    if not job_path.exists(): 
        return {} 
    try: 
        import yaml
 
        data = yaml.safe_load(job_path.read_text(encoding="utf-8")) 
    except Exception: 
        return {} 
    return data if isinstance(data, dict) else {} 
 
 
def collect_run(run_dir: str | Path) -> dict[str, Any]: 
    """Flat summary of a run folder (missing pieces are simply absent).""" 
    from brewery_ai.train import metrics as metrics_mod
 
    run_dir = Path(run_dir) 
    job = _read_job(run_dir) 
    status = _read_json(run_dir / "status.json") 
    final = status.get("final_metrics") or {} 
    eval_summary = _read_json(run_dir / "eval_summary.json") 
    curve = metrics_mod.loss_curve(metrics_mod.read_metrics(run_dir)) 
    out: dict[str, Any] = {"run": run_dir.name, "path": str(run_dir)} 
    for key in ("method", "objective", "model"): 
        if job.get(key) is not None: 
            out[key] = job[key] 
    for key in ("step", "max_steps", "tokens_per_s", "vram_gb", "elapsed_s", "cost_usd"): 
        value = status.get(key) 
        if value is None: 
            value = final.get(key) 
        if value is not None: 
            out[key] = value 
    if "elapsed_s" not in out and isinstance(final.get("train_runtime"), (int, float)): 
        out["elapsed_s"] = final["train_runtime"] 
    if out.get("elapsed_s") is not None: 
        out["runtime_min"] = round(float(out["elapsed_s"]) / 60.0, 2) 
    if curve: 
        out["final_loss"] = round(curve[-1][1], 5) 
    elif isinstance(final.get("train_loss"), (int, float)): 
        out["final_loss"] = round(float(final["train_loss"]), 5) 
    if eval_summary: 
        out["eval_pass_rate"] = eval_summary.get("pass_rate") 
        out["eval_gate"] = "PASS" if eval_summary.get("gate") else "FAIL" 
        ppl = eval_summary.get("perplexity") or {} 
        if ppl.get("mean") is not None: 
            out["eval_perplexity"] = ppl["mean"] 
    out["state"] = status.get("state", "unknown") 
    return out 
 
 
def _cell(value: Any) -> str: 
    if value is None: 
        return "-" 
    if isinstance(value, float): 
        return f"{value:.4g}" 
    return str(value) 
 
 
def compare_rows(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, str, str]]: 
    """(label, a, b) rows for the comparison table (extra keys in either run included).""" 
    keys = list(ROWS) 
    known = {k for k, _ in ROWS} 
    for key in sorted(set(a) | set(b)): 
        if key not in known and key not in ("path", "state"): 
            keys.append((key, key)) 
    return [(label, _cell(a.get(key)), _cell(b.get(key))) for key, label in keys if a.get(key) is not None or b.get(key) is not None] 
 
 
def compare_table(a: dict[str, Any], b: dict[str, Any]) -> str: 
    """A plain-text side-by-side table of two collected runs.""" 
    rows = compare_rows(a, b) 
    name_a, name_b = _cell(a.get("run")), _cell(b.get("run")) 
    width = max([len("metric")] + [len(r[0]) for r in rows]) 
    wa = max([len(name_a)] + [len(r[1]) for r in rows]) 
    lines = [f"{'metric':<{width}}  {name_a:<{wa}}  {name_b}"] 
    lines.append(f"{'-' * width}  {'-' * wa}  {'-' * len(name_b)}") 
    for label, va, vb in rows: 
        lines.append(f"{label:<{width}}  {va:<{wa}}  {vb}") 
    return chr(10).join(lines) 
