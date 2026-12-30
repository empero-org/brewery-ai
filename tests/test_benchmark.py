"""brewery bench: matmul TFLOPS, memory bandwidth, catalog comparison and persistence.""" 
 
from brewery_ai.hardware import benchmark as bm  # type: ignore[attr-defined]


def test_matmul_tflops_on_cpu_is_positive(): 
    assert bm.matmul_tflops(128, "cpu", iters=1) > 0  
 
 
def test_memory_gb_s_on_cpu_is_positive(): 
    assert bm.memory_gb_s(8, "cpu", iters=1) > 0  
 
 
def test_benchmark_on_cpu_returns_a_usable_record(): 
    result = bm.benchmark("cpu", size=64, mb=8, iters=1) 
    assert result["device_type"] == "cpu" 
    assert result["matmul_tflops"] > 0 and result["memory_gb_s"] > 0  
    assert result["size"] == 64  
    assert result["peak_fraction"] is None
 
 
def test_catalog_match_finds_a_gpu(): 
    gpu = bm.catalog_match("NVIDIA B300") 
    assert gpu is not None and gpu.key == "b300" 
    assert bm.catalog_match("something unknown") is None 
 
 
def test_benchmark_compares_to_the_catalog_when_known(monkeypatch): 
    monkeypatch.setattr(bm, "device_name", lambda dev=None: "NVIDIA B300") 
    monkeypatch.setattr(bm, "matmul_tflops", lambda *a, **k: 1300.0) 
    monkeypatch.setattr(bm, "memory_gb_s", lambda *a, **k: 4000.0) 
    result = bm.benchmark("cpu", size=64, mb=8, iters=1) 
    assert result["gpu_key"] == "b300" and result["catalog_tflops"] == 2600  
    assert result["peak_fraction"] == 0.5  
 
 
def test_save_and_read_benchmarks_roundtrip(tmp_path): 
    path = tmp_path / "benchmarks.jsonl" 
    assert bm.read_benchmarks(path) == [] 
    bm.save_benchmark({"device": "x", "matmul_tflops": 1.0}, path) 
    bm.save_benchmark({"device": "y", "matmul_tflops": 2.0}, path) 
    with open(path, "a", encoding="utf-8") as fh: 
        fh.write("not json" + chr(10)) 
    rows = bm.read_benchmarks(path) 
    assert [r["device"] for r in rows] == ["x", "y"] 
 
 
def test_cli_bench_is_registered(): 
    from brewery_ai import cli
 
    args = cli._parser().parse_args(["bench", "--size", "512", "--json"]) 
    assert args.cmd == "bench" and args.size == 512 and args.json is True 

def test_tiny_cpu_tflops_keep_precision():
    assert bm._round_tflops(0.0031) == 0.0031
    assert bm._round_tflops(0.0) == 0.0
    assert bm._round_tflops(12.345) == 12.35


def test_unknown_gpu_has_explicit_empty_comparison_fields(monkeypatch):
    monkeypatch.setattr(bm, "device_name", lambda dev=None: "NVIDIA GB10")
    monkeypatch.setattr(bm, "matmul_tflops", lambda *a, **k: 67.3)
    monkeypatch.setattr(bm, "memory_gb_s", lambda *a, **k: 174.8)
    result = bm.benchmark("cpu", size=64, mb=8, iters=1)
    assert result["gpu_key"] is None
    assert result["catalog_tflops"] is None
    assert result["catalog_vram_gb"] is None
    assert result["peak_fraction"] is None
