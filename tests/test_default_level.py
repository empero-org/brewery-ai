"""The `default_level` setting must actually be honoured."""

from __future__ import annotations

import pytest

from brewery_ai.agent.levels import LEVELS, resolve_level


@pytest.mark.parametrize("key", list(LEVELS))
def test_resolve_level_accepts_the_key(key: str) -> None:
    assert resolve_level(key) == key
    assert resolve_level(key.upper()) == key


def test_resolve_level_accepts_the_menu_number() -> None:
    assert resolve_level("1") == "beginner"
    assert resolve_level("4") == "expert"


def test_resolve_level_accepts_the_menu_title() -> None:
    assert resolve_level("🛠️ Builder") == "builder"
    assert resolve_level("builder") == "builder"


@pytest.mark.parametrize("value", ["", None, "wizard", "0", "9", "nonsense"])
def test_resolve_level_returns_none_for_anything_else(value: object) -> None:
    assert resolve_level(value) is None  # type: ignore[arg-type]


def test_resolve_level_falls_back_to_asking_for_an_unknown_value() -> None:
    """An unusable setting must not pick a level silently."""
    assert resolve_level("guru") is None
