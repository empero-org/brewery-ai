"""Profile taxonomy, category search, and all-profiles export."""

from __future__ import annotations

import json

from brewery_ai import cli, model_profiles
from brewery_ai.models import registry

VALID_CATEGORIES = {
    "text.general",
    "text.reasoning",
    "text.code",
    "text.math",
    "text.multilingual",
    "text.moe",
    "image.generation",
    "image.editing",
    "embedding",
}


def test_every_shipped_profile_has_a_valid_category():
    profiles = registry.load_profiles()
    assert profiles
    for profile in profiles.values():
        assert profile.primary_category in VALID_CATEGORIES, profile.family


def test_registry_search_and_discover_by_category():
    moe = registry.search(category="text.moe")
    assert {model.family for model in moe} == {"qwen3_5_moe", "qwen4_moe"}
    assert {profile.family for profile in registry.discover_by_category("image.generation")} == {"qwen_image", "sdxl"}
    assert registry.search(category="text.code") == []


def test_all_profiles_export_is_deterministic_and_complete():
    first = registry.all_profiles_export()
    second = registry.all_profiles_export()
    assert first == second
    data = json.loads(first)
    assert data["schema_version"] == 1
    families = {row["family"] for row in data["profiles"]}
    assert {"qwen3", "qwen4_moe", "qwen_image", "qwen3_embedding"} <= families
    for row in data["profiles"]:
        assert row["primary_category"] in VALID_CATEGORIES
        assert row["variants"]


def test_model_profiles_search_supports_category_and_template_has_category():
    rows = model_profiles.search_profiles(category="text.reasoning")
    assert {row["family"] for row in rows} == {"qwen3", "qwen3_5"}
    assert "primary_category: text.general" in model_profiles.template_yaml()


def test_cli_profiles_search_and_export(tmp_path, capsys):
    args = cli._parser().parse_args(["profiles", "search", "--category", "text.moe"])
    assert cli._profiles(args) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {row["family"] for row in rows} == {"qwen3_5_moe", "qwen4_moe"}
    out = tmp_path / "profiles.json"
    args = cli._parser().parse_args(["profiles", "export", "--out", str(out)])
    assert cli._profiles(args) == 0
    assert json.loads(capsys.readouterr().out)["profiles"] >= 12
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1 and data["profiles"]
