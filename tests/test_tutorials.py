"""Tests for guided tutorials (P6.5): content, level adaptation, aliases, and the tool."""

from __future__ import annotations

import json

from brewery_ai.agent.tutorials import TUTORIALS, get_tutorial


def test_all_tutorials_have_both_depths():
    assert set(TUTORIALS) == {"character-bot", "domain-expert", "style-transfer", "dataset-classifier"}
    for key, t in TUTORIALS.items():
        assert t["title"] and t["goal"] and t["modality"] in ("text", "image", "any"), key
        assert set(t["steps"]) == {"plain", "technical"}, key
        assert t["steps"]["plain"] and t["steps"]["technical"], key
        assert all(isinstance(s, str) and s.strip() for s in t["steps"]["plain"] + t["steps"]["technical"])


def test_get_tutorial_is_level_adaptive():
    b = get_tutorial("character bot", "beginner")
    e = get_tutorial("character-bot", "expert")
    assert b and e and b["use_case"] == e["use_case"] == "character-bot"
    assert b["level"] == "beginner" and e["level"] == "expert"
    assert b["steps"] == TUTORIALS["character-bot"]["steps"]["plain"]
    assert e["steps"] == TUTORIALS["character-bot"]["steps"]["technical"]
    assert b["steps"] != e["steps"]
    # spaced, hyphenated and case-insensitive all resolve
    assert get_tutorial("  Character   Bot ", "hobbyist")["use_case"] == "character-bot"


def test_aliases_and_unknown():
    assert get_tutorial("persona", "hobbyist")["use_case"] == "character-bot"
    assert get_tutorial("classifier", "builder")["use_case"] == "dataset-classifier"
    assert get_tutorial("writing style", "builder")["use_case"] == "style-transfer"
    assert get_tutorial("nonsense-xyz", "beginner") is None
    assert get_tutorial("", "beginner") is None


def test_show_tutorial_tool(project, fake_ui):
    from brewery_ai.agent.tools.base import REGISTRY, ToolContext, run_tool, specs
    from brewery_ai.backends.base import ToolCall
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.settings import Settings

    assert "show_tutorial" in REGISTRY
    # a core tool: offered at every level (so beginners get guided too)
    assert "show_tutorial" in {t.name for t in specs(level="beginner")}

    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=None, jobs=JobManager(project))
    text, err = run_tool(ToolCall("x", "show_tutorial", {"use_case": "character bot"}), ctx)
    assert not err, text
    out = json.loads(text)
    assert out["use_case"] == "character-bot" and out["steps"] and out["level"] == project.state.level

    # an unknown use case returns a helpful note, not an error
    text, err = run_tool(ToolCall("y", "show_tutorial", {"use_case": "nonsense"}), ctx)
    assert not err, text
    assert "note" in json.loads(text)