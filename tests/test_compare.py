"""brewery compare: collect_run and the side-by-side table.""" 
 
import json

from brewery_ai.train.compare import collect_run, compare_rows, compare_table


def _write_run(run_dir, job, status, rows=(), summary=None): 
    run_dir.mkdir(parents=True, exist_ok=True) 
    (run_dir / "job.yaml").write_text("method: " + job["method"] + chr(10) + "objective: " + job["objective"] + chr(10) + "model: " + job["model"] + chr(10), encoding="utf-8") 
    (run_dir / "status.json").write_text(json.dumps(status), encoding="utf-8") 
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + chr(10) for r in rows), encoding="utf-8") 
    if summary is not None: 
        (run_dir / "eval_summary.json").write_text(json.dumps(summary), encoding="utf-8") 
 
 
def test_collect_run_reads_everything(tmp_path): 
    run = tmp_path / "run-a" 
    _write_run(run, {"method": "lora", "objective": "sft", "model": "Qwen/Qwen3-8B"}, {"state": "completed", "step": 10, "max_steps": 10, "tokens_per_s": 1200.0, "vram_gb": 8.5, "elapsed_s": 600.0}, [{"step": 5, "loss": 2.0}, {"step": 10, "loss": 1.25}], {"pass_rate": 0.9, "gate": True, "perplexity": {"mean": 11.2}}) 
    info = collect_run(run) 
    assert info["run"] == "run-a" and info["method"] == "lora" and info["objective"] == "sft" 
    assert info["final_loss"] == 1.25 and info["tokens_per_s"] == 1200.0 and info["runtime_min"] == 10.0  
    assert info["eval_pass_rate"] == 0.9 and info["eval_gate"] == "PASS" and info["eval_perplexity"] == 11.2  
    assert info["state"] == "completed" 
 
 
def test_collect_run_falls_back_to_final_metrics(tmp_path): 
    run = tmp_path / "run-b" 
    _write_run(run, {"method": "qlora", "objective": "dpo", "model": "m"}, {"state": "completed", "final_metrics": {"train_loss": 0.5, "train_runtime": 120.0, "tokens_per_s": 900.0}}) 
    info = collect_run(run) 
    assert info["final_loss"] == 0.5 and info["runtime_min"] == 2.0 and info["tokens_per_s"] == 900.0  
    assert "eval_gate" not in info 
 
 
def test_collect_run_handles_an_empty_folder(tmp_path): 
    info = collect_run(tmp_path / "nothing") 
    assert info["run"] == "nothing" and info["state"] == "unknown" 
 
 
def test_compare_table_shows_both_runs(tmp_path): 
    a = collect_run(tmp_path / "a") 
    b = collect_run(tmp_path / "b") 
    a.update({"method": "lora", "final_loss": 1.25, "tokens_per_s": 1200.0}) 
    b.update({"method": "qlora", "final_loss": 1.5, "tokens_per_s": 900.0}) 
    table = compare_table(a, b) 
    lines = table.splitlines() 
    assert lines[0].split()[:1] == ["metric"] and "a" in lines[0] and "b" in lines[0] 
    assert any("final loss" in line and "1.25" in line and "1.5" in line for line in lines) 
    assert any("tokens/s" in line and "1200" in line and "900" in line for line in lines) 
    rows = compare_rows(a, b) 
    assert ("method", "lora", "qlora") in rows 
 
 
def test_cli_compare_is_registered(): 
    from brewery_ai import cli
 
    args = cli._parser().parse_args(["compare", "a", "b", "--json"]) 
    assert args.cmd == "compare" and args.run_a == "a" and args.run_b == "b" and args.json is True 
