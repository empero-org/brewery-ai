"""Tests for the community model-profile registry helpers (model_profiles.py)."""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from brewery_ai import model_profiles as MP  # type: ignore[attr-defined]
from brewery_ai.models import registry
from brewery_ai.models.schema import ModelProfile


def test_template_is_schema_valid():
    profile = ModelProfile.model_validate(yaml.safe_load(MP.template_yaml()))
    assert profile.family == "my-model"
    assert profile.variants and profile.chat_format and "default" in profile.lora_targets


def test_list_profiles_includes_shipped():
    rows = MP.list_profiles()
    assert {r["family"] for r in rows} >= {"qwen3", "llama3", "gemma3"}
    assert all(r["source"] in ("shipped", "community") for r in rows)
    assert next(r for r in rows if r["family"] == "qwen3")["source"] == "shipped"


def test_search_profiles():
    assert MP.search_profiles("qwen")[0]["family"].startswith("qwen")
    assert all(r["modality"] == "image" for r in MP.search_profiles(modality="image"))
    assert MP.search_profiles("zzz-no-such-model") == []
    assert MP.search_profiles(family="qwen3")


def test_add_installs_valid_community_profile(tmp_path):
    src = tmp_path / "good.yaml"
    src.write_text(yaml.safe_dump(MP.TEMPLATE), encoding="utf-8")
    MP.profiles_dir().mkdir(parents=True, exist_ok=True)
    try:
        dest = MP.add_profile(src)
        assert dest.exists() and dest.parent == MP.profiles_dir()
        registry.load_profiles.cache_clear()
        sources = {r["family"]: r["source"] for r in MP.list_profiles()}
        assert sources.get("my-model") == "community"
        assert all(r["ok"] for r in MP.lint_profiles())  # everything, incl. the new one, lints clean
    finally:
        for f in MP.profiles_dir().glob("*.yaml"):
            f.unlink(missing_ok=True)
        registry.load_profiles.cache_clear()


def test_add_rejects_invalid_profile(tmp_path):
    src = tmp_path / "bad.yaml"
    src.write_text(yaml.safe_dump({"family": "x"}), encoding="utf-8")  # missing required fields
    MP.profiles_dir().mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValidationError):
        MP.add_profile(src)
    assert not (MP.profiles_dir() / "x.yaml").exists()  # nothing installed


def test_lint_flags_broken_community_profile():
    pdir = MP.profiles_dir()
    pdir.mkdir(parents=True, exist_ok=True)
    broken = pdir / "broken.yaml"
    broken.write_text(yaml.safe_dump({"family": "broken", "display_name": "B", "vendor": "V"}), encoding="utf-8")
    try:
        results = {r["profile"]: r for r in MP.lint_profiles()}
        assert results["broken.yaml"]["ok"] is False and results["broken.yaml"]["error"]
        # shipped profiles still lint clean alongside it
        assert results["qwen3.yaml"]["ok"] is True
    finally:
        broken.unlink(missing_ok=True)
        registry.load_profiles.cache_clear()


def test_add_rejects_unsafe_profile_name(tmp_path):  
    src = tmp_path / 'good.yaml'  
    src.write_text(yaml.safe_dump(MP.TEMPLATE), encoding='utf-8')  
    MP.profiles_dir().mkdir(parents=True, exist_ok=True)  
    with pytest.raises(ValueError):  
        MP.add_profile(src, name='../../escape')  
    assert not (MP.profiles_dir().parent / 'escape.yaml').exists()  
    assert not (MP.profiles_dir() / 'escape.yaml').exists()  


def test_invalid_community_profile_does_not_break_the_registry(tmp_path, monkeypatch):  
    pdir = tmp_path / 'profiles'  
    pdir.mkdir()  
    (pdir / 'broken.yaml').write_text(yaml.safe_dump({'family': 'broken', 'display_name': 'B'}), encoding='utf-8')  
    monkeypatch.setenv('BREWERY_AI_PROFILES', str(pdir))  
    registry.load_profiles.cache_clear()  
    try:  
        profiles = registry.load_profiles()  
        assert 'qwen3' in profiles  # shipped profiles still load  
        assert 'broken' not in profiles  
    finally:  
        registry.load_profiles.cache_clear()  
