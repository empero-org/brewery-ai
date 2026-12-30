"""Named, shareable eval suites stored inside the project (``eval_suites/<name>.yaml``).

An eval suite is a plain YAML file in the format :func:`brewery_ai.train.eval.load_suite`
reads, so suites can be committed, copied between projects, or shared as-is. The agent
tools ``save_eval_suite`` / ``list_eval_suites`` and the ``brewery eval add/list/show``
commands manage them; ``run_eval(suite_name=...)`` runs a stored suite.

Kept light: only ``yaml`` and the suite parser/validator from :mod:`brewery_ai.train.eval`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from brewery_ai.train.eval import load_suite

NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
SUITES_DIR = "eval_suites"


def check_name(name: str) -> str:
    if not NAME_RE.match(name or ""):
        raise ValueError("eval suite names may only contain letters, digits, '-', '_' and '.' (max 64 chars)")
    return name


def suites_dir(project: Any) -> Path:
    return Path(project.root) / SUITES_DIR


def list_suites(project: Any) -> list[str]:
    d = suites_dir(project)
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.yaml"))


def suite_path(project: Any, name: str) -> Path:
    return suites_dir(project) / f"{check_name(name)}.yaml"


def save_suite(project: Any, name: str, suite: dict[str, Any]) -> Path:
    """Validate ``suite`` then write it to ``eval_suites/<name>.yaml``; returns the path."""
    if not isinstance(suite, dict) or not (suite.get("items") or suite.get("prompts")):
        raise ValueError("an eval suite needs a non-empty 'items' (or 'prompts') list")
    d = suites_dir(project)
    d.mkdir(parents=True, exist_ok=True)
    path = suite_path(project, name)
    path.write_text(yaml.safe_dump(suite, sort_keys=False, allow_unicode=True), encoding="utf-8")
    load_suite(path)  # round-trip: the saved file must parse and normalise
    return path


def load_named(project: Any, name: str) -> dict[str, Any]:
    """Load and normalise a stored suite by name."""
    path = suite_path(project, name)
    if not path.exists():
        available = ", ".join(list_suites(project)) or "none"
        raise FileNotFoundError(f"no eval suite named {name!r} (available: {available})")
    return load_suite(path)


def load_file(path: str | Path) -> dict[str, Any]:
    """Validate and normalise a suite from an arbitrary file (for ``brewery eval add --from``)."""
    return load_suite(path)