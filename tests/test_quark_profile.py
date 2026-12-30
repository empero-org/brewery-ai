"""Quark family profile: trust_remote_code declaration, registry resolution, LoRA targets, offline job build.

The remote architecture itself is NOT loaded here (that needs the hub repo + GPU); these tests cover
the profile plumbing that makes such models loadable: the declared flag, target names, and guideline
validation in build_job.
"""

from brewery_ai import model_profiles  # type: ignore[attr-defined]
from brewery_ai.models.registry import find_model
from brewery_ai.train.model import load_extra_kwargs

QUARK_BASE = "empero-ai/Quark-150M-128K-Base"


def test_quark_profile_lints():
    results = model_profiles.lint_profiles()
    quark = [r for r in results if r["profile"] == "quark.yaml"]
    assert quark and quark[0]["ok"], quark


def test_quark_variants_resolve():
    ids = [
        "empero-ai/Quark-150M-128K-Base",
        "empero-ai/Quark-150M-32K-Base",
        "empero-ai/Quark-150M-32K-Raw",
        "empero-ai/Quark-150M-128K-Zero",
        "empero-ai/Quark-150M-1M-SFT",
        "empero-ai/Quark-150M-1M-RL",
    ]
    for rid in ids:
        m = find_model(rid)
        assert m is not None, f"{rid} not resolved by the registry"
        assert m.family == "quark" and m.modality == "text"
        assert m.profile.loading.get("trust_remote_code") is True


def test_quark_lora_targets():
    m = find_model(QUARK_BASE)
    assert m.lora_targets("default") == ["q_proj", "kv_proj", "o_proj", "w_gate_up", "w_down"]
    assert m.lora_targets("attention") == ["q_proj", "kv_proj", "o_proj"]
    assert m.lora_targets("mlp") == ["w_gate_up", "w_down"]
    assert set(m.lora_presets()) == {"default", "attention", "mlp"}


def test_load_extra_kwargs_passthrough():
    assert load_extra_kwargs(find_model(QUARK_BASE)) == {"trust_remote_code": True}
    qwen = find_model("Qwen/Qwen3-0.6B")
    assert qwen is not None
    assert load_extra_kwargs(qwen) == {}  # standard architectures never get the flag


def test_build_job_offline_for_quark():
    from brewery_ai.train.config import build_job

    m = find_model(QUARK_BASE)
    job, report = build_job(
        model=m,
        project="quark-test",
        method="lora",
        objective="sft",
        train_path="data/train.jsonl",
        eval_path="data/eval.jsonl",
        num_train=64,
        num_eval=8,
        vram_gb=11.9,
    )
    assert not report["errors"], report["errors"]
    assert job.objective == "sft" and job.method == "lora"