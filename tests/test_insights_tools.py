"""Agent insights tools: benchmark_hardware, compare_runs, dataset_lengths and estimate_cost.""" 
 
from types import SimpleNamespace

import pytest

from brewery_ai.agent.tools import REGISTRY, insights
from brewery_ai.agent.tools.base import ToolError
from brewery_ai.data import toolbox


def _ctx(tmp_path): 
    return SimpleNamespace(project=SimpleNamespace(data_dir=tmp_path / "data", runs_dir=tmp_path / "runs")) 
 
 
def test_the_new_tools_are_registered(): 
    for name in ("benchmark_hardware", "compare_runs", "dataset_lengths", "estimate_cost"): 
        assert name in REGISTRY 
 
 
def test_estimate_cost_uses_the_catalog_price(tmp_path): 
    out = insights.estimate_cost(_ctx(tmp_path), {"gpu": "b300", "hours": 2.0, "num_gpus": 2}) 
    assert out["gpu"] == "b300" and out["num_gpus"] == 2  
    assert out["cost_usd"] == round(out["price_per_hour"] * 2.0 * 2, 2) 
 
 
def test_estimate_cost_rejects_unknown_gpus(tmp_path): 
    with pytest.raises(ToolError): 
        insights.estimate_cost(_ctx(tmp_path), {"gpu": "not-a-gpu", "hours": 1.0}) 
 
 
def test_dataset_lengths_reads_a_project_dataset(tmp_path): 
    ctx = _ctx(tmp_path) 
    ctx.project.data_dir.mkdir(parents=True) 
    toolbox.write_rows([{"messages": [{"role": "user", "content": "hello there"}]}] * 3, ctx.project.data_dir / "d.jsonl") 
    out = insights.dataset_lengths(ctx, {"dataset": "d"}) 
    assert out["rows"] == 3 and out["total_tokens"] > 0  
 
 
def test_dataset_lengths_raises_for_a_missing_dataset(tmp_path): 
    with pytest.raises(ToolError): 
        insights.dataset_lengths(_ctx(tmp_path), {"dataset": "nope"}) 
 
 
def test_compare_runs_returns_a_table(tmp_path): 
    ctx = _ctx(tmp_path) 
    for name, loss in (("run-a", 1.2), ("run-b", 1.5)): 
        run = ctx.project.runs_dir / name 
        run.mkdir(parents=True) 
        (run / "job.yaml").write_text("method: lora" + chr(10) + "objective: sft" + chr(10) + "model: m" + chr(10), encoding="utf-8") 
        (run / "metrics.jsonl").write_text("{\"step\": 1, \"loss\": " + str(loss) + "}" + chr(10), encoding="utf-8") 
    out = insights.compare_runs(ctx, {"run_a": "run-a", "run_b": "run-b"}) 
    assert "final loss" in out["table"] and "1.2" in out["table"] and "1.5" in out["table"] 
 
 
def test_compare_runs_accepts_a_unique_substring(tmp_path): 
    ctx = _ctx(tmp_path) 
    (ctx.project.runs_dir / "run-xyz").mkdir(parents=True) 
    out = insights.compare_runs(ctx, {"run_a": "xyz", "run_b": "run-xyz"}) 
    assert out["a"]["run"] == "run-xyz" 
 
 
def test_compare_runs_raises_for_unknown_runs(tmp_path): 
    with pytest.raises(ToolError): 
        insights.compare_runs(_ctx(tmp_path), {"run_a": "a", "run_b": "b"}) 
 
 
def test_benchmark_hardware_runs_and_saves(monkeypatch, tmp_path): 
    from brewery_ai.hardware import benchmark as bm
 
    saved = [] 
    monkeypatch.setattr(bm, "save_benchmark", lambda result: saved.append(result)) 

    out = insights.benchmark_hardware(_ctx(tmp_path), {"size": 512})
    assert out["matmul_tflops"] > 0 and out["memory_gb_s"] > 0  
    assert len(saved) == 1  
