"""P7.2: licence-compliance guards.

The rule machinery (card notices, repo-name prefix/suggestion) lives in `package/card.py`
and is exercised for specific families in test_models.py / test_remote_card.py. These tests
are the *completeness guard* the roadmap asks for: every model family - shipped today, or
contributed to the community registry later - must carry full licence rules, and the
naming restrictions must be enforced for all of them, not just Llama.
"""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from brewery_ai.models import registry
from brewery_ai.package.card import check_repo_name, suggest_repo_name


def test_every_shipped_family_has_complete_licence_rules():
    incomplete = [
        family
        for family, profile in registry.load_profiles().items()
        if not (profile.license.id and profile.license.name and profile.license.url)
    ]
    assert not incomplete, f"profiles missing licence rules (id/name/url): {incomplete}"
    # and there is at least one family to check
    assert registry.load_profiles()


def test_name_prefix_rules_hold_for_every_model():
    """Any family declaring a licence name_prefix must have it enforced (generalises the Llama test)."""
    checked = 0
    for info in registry.all_models():
        prefix = info.license.name_prefix
        if not prefix:
            continue
        checked += 1
        # a derivative name that ignores the prefix is a problem ...
        assert check_repo_name("me/pirate-bot", info), f"{info.id}: name_prefix {prefix!r} not enforced"
        # ... and suggesting a name prepends it
        assert suggest_repo_name("pirate-bot", info).lower().startswith(prefix.lower())
    assert checked >= 1, "expected at least one family with a licence name_prefix (Llama)"


def test_community_profile_without_licence_is_rejected(tmp_path):
    """A community profile cannot skip licence rules: LicenseInfo is a required ModelProfile field."""
    from brewery_ai import model_profiles as MP

    bad = dict(MP.TEMPLATE)
    bad.pop("license")
    src = tmp_path / "nolic.yaml"
    src.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValidationError):
        MP.add_profile(src)
    assert not (MP.profiles_dir() / "my-model.yaml").exists()  # nothing installed