"""Community profile moderation gate and proposal archive."""

from __future__ import annotations

import json

import pytest
import yaml

from brewery_ai import model_profiles as MP
from brewery_ai.models import moderation, registry
from brewery_ai.models.schema import ModelProfile


def _template(**changes):
    data = dict(MP.TEMPLATE)
    data.update(changes)
    return data


def test_template_passes_moderation():
    profile = ModelProfile.model_validate(_template())
    verdict = moderation.validate_profile(profile)
    assert verdict.accepted and not verdict.reasons


def test_moderation_rejects_missing_category_summary_and_guidelines():
    profile = ModelProfile.model_validate(_template(primary_category="", summary="", guidelines={}))
    verdict = moderation.validate_profile(profile)
    assert not verdict.accepted
    assert any("primary_category" in reason for reason in verdict.reasons)
    assert any("summary" in reason for reason in verdict.reasons)
    assert any("guidelines" in reason for reason in verdict.reasons)


def test_add_profile_archives_accepted_proposal(monkeypatch, tmp_path):
    monkeypatch.setenv("BREWERY_AI_HOME", str(tmp_path / "home"))
    src = tmp_path / "good.yaml"
    src.write_text(yaml.safe_dump(_template()), encoding="utf-8")
    dest = MP.add_profile(src)
    assert dest.is_file()
    archives = list(moderation.archive_dir().rglob("*.json"))
    assert len(archives) == 1
    record = json.loads(archives[0].read_text(encoding="utf-8"))
    assert record["accepted"] is True and record["profile"]["family"] == "my-model"


def test_add_profile_rejects_and_archives_bad_proposal(monkeypatch, tmp_path):
    monkeypatch.setenv("BREWERY_AI_HOME", str(tmp_path / "home"))
    src = tmp_path / "bad.yaml"
    src.write_text(yaml.safe_dump(_template(summary="")), encoding="utf-8")
    with pytest.raises(ValueError, match="moderation"):
        MP.add_profile(src)
    assert not (MP.profiles_dir() / "my-model.yaml").exists()
    archives = list(moderation.archive_dir().rglob("*.json"))
    assert len(archives) == 1
    record = json.loads(archives[0].read_text(encoding="utf-8"))
    assert record["accepted"] is False and any("summary" in reason for reason in record["reasons"])


def test_load_profiles_archives_rejected_once_and_skips_it(monkeypatch, tmp_path):
    monkeypatch.setenv("BREWERY_AI_HOME", str(tmp_path / "home"))
    pdir = tmp_path / "profiles"
    pdir.mkdir()
    (pdir / "bad.yaml").write_text(yaml.safe_dump(_template(family="bad", summary="")), encoding="utf-8")
    monkeypatch.setenv("BREWERY_AI_PROFILES", str(pdir))
    registry.load_profiles.cache_clear()
    try:
        assert "bad" not in registry.load_profiles()
        archives = list(moderation.archive_dir().rglob("*.json"))
        assert len(archives) == 1
        registry.load_profiles.cache_clear()
        assert "bad" not in registry.load_profiles()
        assert len(list(moderation.archive_dir().rglob("*.json"))) == 1
    finally:
        registry.load_profiles.cache_clear()


def test_legacy_missing_category_loads_with_warning(monkeypatch, tmp_path):
    monkeypatch.setenv("BREWERY_AI_HOME", str(tmp_path / "home"))
    pdir = tmp_path / "profiles"
    pdir.mkdir()
    (pdir / "legacy.yaml").write_text(yaml.safe_dump(_template(family="legacy", primary_category="")), encoding="utf-8")
    monkeypatch.setenv("BREWERY_AI_PROFILES", str(pdir))
    registry.load_profiles.cache_clear()
    try:
        assert "legacy" in registry.load_profiles()
        record = json.loads(next(moderation.archive_dir().rglob("*.json")).read_text(encoding="utf-8"))
        assert record["accepted"] is True and any("primary_category" in warning for warning in record["warnings"])
    finally:
        registry.load_profiles.cache_clear()


def test_lint_profiles_includes_moderation_verdicts(monkeypatch, tmp_path):
    monkeypatch.setenv("BREWERY_AI_HOME", str(tmp_path / "home"))
    results = {row["profile"]: row for row in MP.lint_profiles()}
    assert results["qwen3.yaml"]["ok"] is True
    assert results["qwen3.yaml"]["moderation"]["accepted"] is True
