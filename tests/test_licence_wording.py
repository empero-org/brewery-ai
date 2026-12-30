"""The licence wording must match the actual LICENSE, everywhere it is stated.

Brewery is released under the Empero Research License v1.0: free for
non-commercial research use, with a commercial licence required for commercial
use. That is not OSI open source, so the app must not call itself open
source - least of all in the system prompt, where the AI repeats it to every
user in the product's own voice.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from brewery_ai.agent.prompts import build_system_prompt

REPO = Path(__file__).resolve().parent.parent

# "Open source" in the sense of OSI-approved: the words that would be wrong here.
OPEN_SOURCE_CLAIMS = (
    r"open[- ]source",
    r"\bFOSS\b",
    r"free software",
    r"MIT[- ]licensed\b",
)


def _readme_and_docs() -> list[tuple[str, str]]:
    files = [REPO / "README.md", *sorted((REPO / "docs").glob("*.md"))]
    return [(str(f.relative_to(REPO)), f.read_text(encoding="utf-8")) for f in files if f.exists()]


def test_system_prompt_does_not_claim_open_source():
    """The Brewmaster repeats this to every user - it must not misstate the licence."""
    prompt = build_system_prompt()
    lowered = prompt.lower()
    for pattern in OPEN_SOURCE_CLAIMS:
        assert not re.search(pattern, lowered), f"system prompt claims {pattern!r}: {prompt[:200]}"


def test_system_prompt_states_the_real_licence_position():
    prompt = build_system_prompt()
    assert "free for non-commercial research" in prompt.lower()


@pytest.mark.parametrize("name,text", _readme_and_docs())
def test_docs_do_not_claim_open_source(name: str, text: str) -> None:
    for pattern in OPEN_SOURCE_CLAIMS:
        found = re.search(pattern, text, flags=re.IGNORECASE)
        assert not found, f"{name} claims {found.group(0)!r}, but the licence is the non-commercial Empero Research License"


def test_pyproject_license_metadata_is_valid_pep639():
    """`LicenseRef-Empero-Research-1.0` is legal metadata, but it must ship the licence text.

    PEP 639: a custom LicenseRef must have its text included via license-files, and
    the legacy `License ::` classifiers must not be mixed in with License-Expression.

    Parsed with a regex rather than `tomllib`, which only exists from Python 3.11
    and this project supports 3.10.
    """
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")

    license_value = re.search(r'^license\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    assert license_value is not None, "pyproject.toml must declare a license"
    assert license_value.group(1) == "LicenseRef-Empero-Research-1.0"

    files_value = re.search(r'^license-files\s*=\s*\[([^\]]*)\]', text, flags=re.MULTILINE)
    assert files_value is not None, "pyproject.toml must declare license-files"
    assert [f.strip().strip('"') for f in files_value.group(1).split(",") if f.strip()] == ["LICENSE"]
    assert (REPO / "LICENSE").exists(), "the referenced licence file must exist"

    classifiers = re.search(r'^classifiers\s*=\s*\[(.*?)\n\]', text, flags=re.MULTILINE | re.DOTALL)
    assert classifiers is not None
    assert "License ::" not in classifiers.group(1), (
        "License-Expression and License :: classifiers must not be mixed (PEP 639)"
    )


def test_license_text_is_the_empero_research_license() -> None:
    """The licence file is the source of truth the wording must match."""
    text = (REPO / "LICENSE").read_text(encoding="utf-8")
    assert "EMPERO RESEARCH LICENSE" in text
    assert "Non-Commercial Research Use" in text
    assert "2,000,000" not in text, "the old Brewery License revenue threshold must be gone"
