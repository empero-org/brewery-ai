"""Insights: hardware benchmark, run comparison, dataset statistics and cost estimates.""" 
 
from __future__ import annotations

from pathlib import Path
from typing import Any

from brewery_ai.agent.tools.base import ToolContext, ToolError, tool


def _run_dir(ctx: ToolContext, name: str) -> Path: 
    """The folder of a run of this project: exact folder name, or a unique substring.""" 
    runs = ctx.project.runs_dir 
    direct = runs / name 
    if direct.is_dir(): 
        return direct 
    matches = [p for p in runs.glob("*" + name + "*") if p.is_dir()] 
    if len(matches) == 1: 
        return matches[0] 
    known = ", ".join(sorted(p.name for p in runs.iterdir() if p.is_dir())[:12]) if runs.exists() else "" 
    raise ToolError(f"no run folder matches {name!r}; runs: {known or 'none yet'}") 
 
 
@tool( 
    "benchmark_hardware", 
    "Measure this computer GPU: bf16 matmul TFLOPS and memory bandwidth, compared to the catalog peak. Saves the result.", 
    {"size": {"type": "integer", "description": "matmul size (default 4096 on GPU, 1024 on CPU)"}}, 
    activity="benchmarking the GPU", 
) 
def benchmark_hardware(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]: 
    from brewery_ai.hardware import benchmark as bm
 
    result = bm.benchmark(size=args.get("size")) 
    try: 
        bm.save_benchmark(result) 
    except OSError: 
        pass 
    return result 
 
 
@tool( 
    "compare_runs", 
    "Compare two runs of this project side by side: method, loss, tokens/s, VRAM, runtime, eval score and cost.", 
    {"run_a": {"type": "string"}, "run_b": {"type": "string"}}, 
    ["run_a", "run_b"], 
) 
def compare_runs(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]: 
    from brewery_ai.train.compare import collect_run, compare_table
 
    a = collect_run(_run_dir(ctx, args["run_a"])) 
    b = collect_run(_run_dir(ctx, args["run_b"])) 
    return {"table": compare_table(a, b), "a": a, "b": b} 
 
 
@tool( 
    
"dataset_lengths",
    "Length statistics and token budget of a dataset of this project (or a path): percentiles, mean and total tokens.", 
    {"dataset": {"type": "string", "description": "dataset name in this project or a path to a JSONL file"}}, 
    ["dataset"], 
)
def dataset_lengths(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    from brewery_ai.data import toolbox
 
    name = args["dataset"] 
    path = Path(name) 
    if not path.exists(): 
        path = ctx.project.data_dir / (name if name.endswith(".jsonl") else name + ".jsonl") 
    if not path.exists(): 
        raise ToolError(f"dataset not found: {name}") 
    info = toolbox.length_stats(toolbox.read_rows(path)) 
    info["dataset"] = str(path) 
    return info 
 
 
@tool( 
    "estimate_cost", 
    "Rental cost estimate: catalog price per hour of a GPU times hours and number of GPUs.", 
    { 
        "gpu": {"type": "string", "description": "catalog GPU key or name (e.g. b300, a100_80)"}, 
        "hours": {"type": "number", "description": "estimated hours"}, 
        "num_gpus": {"type": "integer", "description": "number of GPUs (default 1)"}, 
        "provider": {"type": "string", "description": "rental provider (default: cheapest)"}, 
    }, 
    ["gpu", "hours"], 
) 
def estimate_cost(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]: 
    from brewery_ai.hardware import cost as cost_mod
    from brewery_ai.hardware.gpus import BY_KEY, identify
 
    gpu = BY_KEY.get(args["gpu"]) or identify(args["gpu"]) 
    if gpu is None: 
        raise ToolError(f"unknown GPU: {args['gpu']}") 
    hours = float(args["hours"]) 
    num_gpus = int(args.get("num_gpus") or 1) 
    price = cost_mod.price_for(gpu.key, args.get("provider")) 
    total = cost_mod.cost_usd(gpu.key, hours, args.get("provider"), num_gpus=num_gpus) 
    if price is None or total is None: 
        raise ToolError(f"the catalog has no rental price for {gpu.name}") 
    return {"gpu": gpu.key, "name": gpu.name, "price_per_hour": price, "hours": hours, "num_gpus": num_gpus, "cost_usd": total} 
