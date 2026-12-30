"""GRPO reward presets and verifier audit."""

from __future__ import annotations

import json

import pytest

from brewery_ai import verifiers as V


def test_dense_token_f1_gives_partial_credit():
    v = V.DenseTokenF1Verifier(expected="the answer is 42")
    assert v.verify("q", "the answer is 42") == 1.0
    assert 0.0 < v.verify("q", "the answer is 43") < 1.0
    assert v.verify("q", "unrelated") == 0.0
    assert v.verify("q", "```\nthe answer is 42\n```") == 1.0


def test_format_floor_and_reward_presets():
    base = V.ExactMatchVerifier(expected="42")
    assert base.verify("q", "42") == 1.0
    floor = V.FormatFloorVerifier(base=base, regex=r"\d+", floor=0.25)
    assert floor.verify("q", "42") == 1.0
    assert floor.verify("q", "43") == 0.25
    assert floor.verify("q", "no digits") == 0.0
    assert isinstance(V.apply_reward_preset(base, "token_f1"), V.DenseTokenF1Verifier)
    assert isinstance(V.apply_reward_preset(base, "format_floor", format_regex=r"\d+"), V.FormatFloorVerifier)
    assert V.apply_reward_preset(base, "binary") is base
    with pytest.raises(ValueError):
        V.apply_reward_preset(V.FormatVerifier(regex="x"), "token_f1")
    with pytest.raises(ValueError):
        V.apply_reward_preset(base, "bogus")


def test_verifier_from_spec_supports_shaping():
    assert isinstance(V.verifier_from_spec({"type": "token_f1", "expected": "42"}), V.DenseTokenF1Verifier)
    shaped = V.verifier_from_spec({"type": "exact", "expected": "42", "shape": "token_f1"})
    assert isinstance(shaped, V.DenseTokenF1Verifier)
    floor = V.verifier_from_spec({"type": "format_floor", "base": {"type": "exact", "expected": "42"}, "regex": r"\d+", "floor": 0.2})
    assert isinstance(floor, V.FormatFloorVerifier)
    with pytest.raises(ValueError):
        V.verifier_from_spec({"type": "format_floor"})


def test_audit_verifier_reports_empty_format_and_label_metrics():
    verifier = V.ExactMatchVerifier(expected="42")
    cases = [
        {"prompt": "q", "completion": "42", "label": True, "domain": "math"},
        {"prompt": "q", "completion": "43", "label": False, "domain": "math"},
        {"prompt": "q", "completion": "nope", "label": True, "domain": "other"},
    ]
    report = V.audit_verifier(verifier, cases)
    assert report["cases"] == 3
    assert report["accuracy"] == pytest.approx(2 / 3)
    assert report["precision"] == 1.0
    assert report["recall"] == 0.5
    assert report["domains"]["math"]["cases"] == 2
    assert report["format_sensitivity"] >= 0.0
    assert report["empty_scores"]["?"] == 0.0
    assert report["ok"] is True


def test_audit_verifier_flags_empty_false_positive_and_constant_reward():
    class AlwaysPositive:
        name = "always"

        def verify(self, prompt: str, completion: str) -> float:
            return 1.0

    report = V.audit_verifier(AlwaysPositive(), [{"prompt": "q", "completion": "x"}])
    assert any("empty" in warning for warning in report["warnings"])
    assert any("constant" in warning for warning in report["warnings"])
    assert report["ok"] is False


def test_build_job_grpo_reward_preset_roundtrip(tmp_path):
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    model = get_model("Qwen/Qwen3-0.6B")
    job, report = build_job(
        model=model, project="t", method="lora", objective="grpo",
        train_path=str(tmp_path / "train.jsonl"), eval_path=None, num_train=16, vram_gb=24,
        overrides={"rollouts": 2, "reward_preset": "format_floor", "format_floor": 0.2, "format_regex": r"\d+"},
    )
    assert not report["errors"], report
    assert job.grpo is not None
    assert job.grpo.reward_preset == "format_floor"
    assert job.grpo.format_floor == 0.2 and job.grpo.format_regex == r"\d+"


def test_cli_verifier_audit(tmp_path, capsys):
    from brewery_ai import cli

    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"type": "exact", "expected": "42"}), encoding="utf-8")
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        "\n".join(json.dumps(row) for row in [
            {"prompt": "q", "completion": "42", "label": True},
            {"prompt": "q", "completion": "43", "label": False},
        ]) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "audit.json"
    assert cli.main(["verifier", "audit", "--spec", str(spec), "--cases", str(cases), "--out", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cases"] == 2 and report["accuracy"] == 1.0 and out.is_file()
