"""Tests for shareable training recipes (recipe.py)."""

from __future__ import annotations

import pytest
import yaml

from brewery_ai import recipe as R  # type: ignore[attr-defined]


def test_recipe_roundtrip_and_validation():
    r = R.Recipe(name="x", base_model="Qwen/Qwen3-8B", objective="dpo", method="lora", overrides={"beta": 0.2}, eval_suite_name="suite", notes="n")
    assert R.Recipe.from_dict(r.to_dict()) == r
    with pytest.raises(ValueError):
        R.Recipe.from_dict({"base_model": "x"})  # no name
    with pytest.raises(ValueError):
        R.Recipe.from_dict({"name": "x", "base_model": "y", "objective": "bogus"})
    with pytest.raises(ValueError):
        R.Recipe.from_dict({"name": "x", "base_model": "y", "method": "bogus"})
    with pytest.raises(ValueError):
        R.Recipe.from_dict("not a mapping")


def _draft_job(project):
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    m = get_model("Qwen/Qwen3-8B")
    job, rep = build_job(model=m, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0)
    assert not rep["errors"]
    project.state.drafts[job.job_id] = {**job.model_dump(mode="json"), "_training_set": "sft"}
    project.save()
    return job


def test_export_from_draft(project):
    job = _draft_job(project)
    r = R.export_recipe(project, job.job_id, "my-recipe", notes="test")
    assert r.base_model == job.base_model and r.objective == "sft" and r.method == "lora"
    assert r.overrides["learning_rate"] == job.optim.learning_rate
    assert r.overrides["lora_rank"] == job.lora.rank
    assert R.list_recipes(project) == ["my-recipe"]
    assert R.load_recipe(project, "my-recipe").overrides == r.overrides


def test_try_recipe_swaps_user_data(project):
    job = _draft_job(project)
    R.export_recipe(project, job.job_id, "shareable")
    proposal = R.try_recipe(project, "shareable", "my-own-set")
    assert proposal["training_set"] == "my-own-set"
    assert proposal["objective"] == "sft" and proposal["method"] == "lora"
    assert proposal["overrides"]["learning_rate"] == job.optim.learning_rate
    assert "eval_suite_name" not in proposal  # no suite attached


def test_export_with_suite_name(project):
    from brewery_ai import suites

    suites.save_suite(project, "gate", {"items": [{"prompt": "hi"}]})
    job = _draft_job(project)
    r = R.export_recipe(project, job.job_id, "with-suite", suite_name="gate")
    assert r.eval_suite_name == "gate" and r.eval_suite["items"][0]["prompt"] == "hi"
    assert R.try_recipe(project, "with-suite", "set")["eval_suite_name"] == "gate"


def test_import_recipe(project, tmp_path):
    src = tmp_path / "r.yaml"
    src.write_text(yaml.safe_dump(R.Recipe(name="imported", base_model="Qwen/Qwen3-8B", overrides={"epochs": 2}).to_dict()), encoding="utf-8")
    r = R.import_recipe(project, src)
    assert r.name == "imported" and "imported" in R.list_recipes(project)
    assert R.load_recipe(project, "imported").overrides == {"epochs": 2}
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"name": "x"}), encoding="utf-8")  # no base_model
    with pytest.raises(ValueError):
        R.import_recipe(project, bad)


def test_import_recipe_materialises_embedded_suite(project, tmp_path):
    from brewery_ai import suites

    recipe = R.Recipe(
        name="with-suite",
        base_model="Qwen/Qwen3-8B",
        eval_suite_name="gate",
        eval_suite={"name": "gate", "items": [{"prompt": "hi", "expect": {"contains": "ho"}}]},
    )
    src = tmp_path / "r.yaml"
    src.write_text(yaml.safe_dump(recipe.to_dict()), encoding="utf-8")
    R.import_recipe(project, src)
    assert suites.list_suites(project) == ["gate"]  # the suite travels with the import, not just the reference
    suites.load_named(project, "gate")  # and it loads back
    assert R.try_recipe(project, "with-suite", "set")["eval_suite_name"] == "gate"


def test_import_recipe_derives_suite_name_from_embedded_suite(project, tmp_path):
    from brewery_ai import suites

    recipe = R.Recipe(
        name="anonymous-suite",
        base_model="Qwen/Qwen3-8B",
        eval_suite={"name": "inner", "items": [{"prompt": "hi"}]},
    )
    assert recipe.eval_suite_name is None
    src = tmp_path / "r.yaml"
    src.write_text(yaml.safe_dump(recipe.to_dict()), encoding="utf-8")
    r = R.import_recipe(project, src)
    assert r.eval_suite_name == "inner" and suites.list_suites(project) == ["inner"]


def test_load_missing_recipe(project):
    with pytest.raises(FileNotFoundError):
        R.load_recipe(project, "nope")


def test_export_from_direct_run_folder(project):
    job = _draft_job(project)
    project.state.drafts.clear()
    run_dir = project.root / "r5_u60"
    job.save(run_dir / "job.yaml")
    project.save()
    r = R.export_recipe(project, job.job_id, "direct-run")
    assert r.base_model == job.base_model
    assert R._load_job(project, "r5_u60").job_id == job.job_id
