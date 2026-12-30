"""Cost tracking: catalog prices, job cost, cost in final metrics and brewery estimate.""" 
 
from types import SimpleNamespace

from brewery_ai.hardware import cost  # type: ignore[attr-defined]
from brewery_ai.train import telemetry  # type: ignore[attr-defined]


def test_price_for_known_and_unknown_gpus(): 
    price = cost.price_for("b300") 
    assert price is not None and price > 0  
    assert cost.price_for("unknown-card") is None 
    assert cost.price_for(None) is None 
 
 
def test_cost_usd_multiplies_price_hours_and_gpus(): 
    price = cost.price_for("b300") 
    assert cost.cost_usd("b300", 2.0) == round(price * 2.0, 2) 
    assert cost.cost_usd("b300", 2.0, num_gpus=2) == round(price * 4.0, 2) 
    assert cost.cost_usd("b300", 0) is None and cost.cost_usd("b300", None) is None 
    assert cost.cost_usd("unknown", 2.0) is None 
 
 
def test_job_cost_usd_uses_seconds(): 
    price = cost.price_for("b300") 
    assert cost.job_cost_usd("b300", 3600) == round(price, 2) 
    assert cost.job_cost_usd("b300", 0) is None 
 
 
def test_estimate_job_cost_respects_num_gpus(): 
    job = SimpleNamespace(runtime=SimpleNamespace(num_gpus=2)) 
    price = cost.price_for("b300") 
    assert cost.estimate_job_cost(job, 1.0, "b300") == round(price * 2.0, 2) 
 
 
def test_cost_metrics_reports_cost_for_a_finished_run(monkeypatch): 
    monkeypatch.setattr(telemetry, "current_gpu_key", lambda: "b300") 
    job = SimpleNamespace(runtime=SimpleNamespace(num_gpus=1)) 
    out = telemetry.cost_metrics({"train_runtime": 3600.0}, job) 
    assert out["cost_usd"] == round(cost.price_for("b300"), 2) 
    assert telemetry.cost_metrics({}, job) == {} 
    monkeypatch.setattr(telemetry, "current_gpu_key", lambda: None) 
    assert telemetry.cost_metrics({"train_runtime": 3600.0}, job) == {} 
 
 
def test_cli_estimate_is_registered(): 
    from brewery_ai import cli
 
    args = cli._parser().parse_args(["estimate", "job.yaml", "--gpu", "b300", "--provider", "runpod"]) 
    assert args.cmd == "estimate" and args.gpu == "b300" and args.provider == "runpod" and args.job == "job.yaml" 
