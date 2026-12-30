"""Quick hardware benchmark: bf16 matmul TFLOPS and memory copy bandwidth. 
 
brewery bench runs these two kernels on the current device, prints the achieved numbers 
next to the catalog peak and appends the result to benchmarks.jsonl so later 
estimates and calibration can use real throughput instead of a paper number. 
""" 
 
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

BENCHMARKS_FILE = "benchmarks.jsonl" 
DEFAULT_SIZE = 4096 
CPU_SIZE = 1024 
 
 
def _device(device: Any = None): 
    import torch
 
    if device is not None: 
        return torch.device(device) 
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") 
 
 
def _sync(dev) -> None: 
    import torch
 
    if dev.type == "cuda": 
        torch.cuda.synchronize(dev) 
 
 
def matmul_tflops(size: int = DEFAULT_SIZE, device: Any = None, iters: int = 3, dtype: Any = None) -> float: 
    """Achieved bf16 (fp32 on CPU) matrix-multiply TFLOPS on the device.""" 
    import torch
 
    dev = _device(device) 
    if dtype is None: 
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32 
    a = torch.randn(size, size, device=dev, dtype=dtype) 
    b = torch.randn(size, size, device=dev, dtype=dtype) 
    torch.matmul(a, b)  # warm up (cuBLAS init) 
    _sync(dev) 
    t0 = time.perf_counter() 
    for _ in range(max(1, iters)): 
        torch.matmul(a, b) 
    _sync(dev) 
    elapsed = max(time.perf_counter() - t0, 1e-9) 
    return _round_tflops(2.0 * size ** 3 * max(1, iters) / elapsed / 1e12) 
 
 
def memory_gb_s(mb: int = 256, device: Any = None, iters: int = 5) -> float: 
    """Achieved copy bandwidth in GB/s (read + write counted).""" 
    import torch
 
    dev = _device(device) 
    n = max(1, int(mb * 1024 * 1024 // 4)) 
    a = torch.empty(n, device=dev, dtype=torch.float32) 
    b = torch.empty(n, device=dev, dtype=torch.float32) 
    b.copy_(a) 
    _sync(dev) 
    t0 = time.perf_counter() 
    for _ in range(max(1, iters)): 
        b.copy_(a) 
    _sync(dev) 
    elapsed = max(time.perf_counter() - t0, 1e-9) 
    return round(2.0 * n * 4 * max(1, iters) / elapsed / 1e9, 1) 
 
 
def device_name(device: Any = None) -> str: 
    import torch
 
    dev = _device(device) 
    if dev.type == "cuda": 
        return torch.cuda.get_device_name(dev) 
    return f"{dev.type} ({torch.get_num_threads()} threads)" 
 
 
def catalog_match(name: str) -> Any:
    """The catalog GPU for a device name (None when the name is not in the catalog).""" 
    from brewery_ai.hardware.gpus import identify
 
    return identify(name) 
 
 
def benchmark(device: Any = None, size: int | None = None, mb: int = 256, iters: int = 3) -> dict[str, Any]: 
    """Run the benchmark on the device and return a JSON-ready dict.""" 
    dev = _device(device) 
    if size is None: 
        size = DEFAULT_SIZE if dev.type == "cuda" else CPU_SIZE 
    name = device_name(dev) 
    gpu = catalog_match(name) 
    result: dict[str, Any] = { 
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), 
        "device": name, 
        "device_type": dev.type, 
        "size": int(size), 
        "matmul_tflops": matmul_tflops(size, dev, iters=iters), 
        "memory_gb_s": memory_gb_s(mb if dev.type == "cuda" else max(16, mb // 16), dev),
        # Keep comparison fields present for uncatalogued devices; None means no verified peak.
        "gpu_key": None,
        "catalog_tflops": None,
        "catalog_vram_gb": None,
        "peak_fraction": None,
    } 
    if gpu is not None: 
        result["gpu_key"] = gpu.key 
        result["catalog_tflops"] = gpu.tflops 
        result["catalog_vram_gb"] = gpu.vram_gb 
        if gpu.tflops: 
            result["peak_fraction"] = round(result["matmul_tflops"] / gpu.tflops, 3) 
    return result 
 
 
def save_benchmark(result: dict[str, Any], path: str | Path | None = None) -> Path: 
    """Append one result to benchmarks.jsonl (default: next to the other Brewery config files).""" 
    from brewery_ai.paths import config_dir
 
    target = Path(path) if path is not None else config_dir() / BENCHMARKS_FILE 
    target.parent.mkdir(parents=True, exist_ok=True) 
    with open(target, "a", encoding="utf-8") as fh: 
        fh.write(json.dumps(result, ensure_ascii=False) + chr(10)) 
    return target 
 
 
def read_benchmarks(path: str | Path | None = None) -> list[dict[str, Any]]: 
    """Rows of benchmarks.jsonl in order (broken lines skipped).""" 
    from brewery_ai.paths import config_dir
 
    target = Path(path) if path is not None else config_dir() / BENCHMARKS_FILE 
    if not target.exists(): 
        return [] 
    rows: list[dict[str, Any]] = [] 
    for line in target.read_text(encoding="utf-8").splitlines(): 
        line = line.strip() 
        if not line: 
            continue 
        try: 
            row = json.loads(line) 
        except ValueError: 
            continue 
        if isinstance(row, dict): 
            rows.append(row) 
    return rows 

def _round_tflops(value: float) -> float:
    """Two decimals are fine for GPUs; tiny CPU results keep 4 so they do not read as 0.0."""
    return round(value, 2 if value >= 0.1 else 4)
