"""Community model-profile registry helpers (roadmap P6.1).

Profiles are plain YAML validated against the ``ModelProfile`` schema. Shipped profiles live
in the package; community profiles are installed into ``<config dir>/profiles`` (or any folder
in ``$BREWERY_AI_PROFILES``) and picked up by ``registry.load_profiles``. Because a job embeds
a snapshot of its profile, a community profile works on remote workers with **no backend
change** - which is the whole point of the registry.

This module is the logic behind ``brewery profiles list/search/add/validate/template`` and the
schema lint ``brewery doctor`` runs.
"""

from __future__ import annotations

import re
import shutil
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from brewery_ai.models import registry
from brewery_ai.models.schema import ModelProfile
from brewery_ai.paths import config_dir

NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")


def check_name(name: str) -> str:
    if not isinstance(name, str) or not NAME_RE.match(name) or name in (".", ".."):
        raise ValueError("profile names may only contain letters, digits, dash, underscore and dot (max 64 chars): " + repr(name))
    return name


# A minimal, schema-valid text profile to contribute: edit family / license / chat_format /
# lora_targets / variants for the real model. `brewery profiles template` prints it.
TEMPLATE: dict[str, Any] = {
    "family": "my-model",
    "display_name": "My Model",
    "vendor": "your name here",
    "modality": "text",
    "primary_category": "text.general",
    "summary": "One line about this model family and what it is good at.",
    "license": {"id": "apache-2.0", "name": "Apache License 2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0"},
    "requirements": {"transformers": ">=4.51"},
    "loading": {"auto_class": "causal_lm", "attn_implementation": "sdpa"},
    "chat_format": {"assistant_header": "<|assistant|>\n", "turn_end": ["<|end|>"], "reasoning": "none"},
    "stop_tokens": ["<|end|>"],
    "lora_targets": {"default": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    "sampling": {"default": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}},
    "guidelines": {"system_prompt": "You are a helpful assistant."},
    "variants": [
        {
            "id": "you/my-model-1b",
            "label": "my-model-1b",
            "kind": "instruct",
            "params_b": 1.0,
            "layers": 24,
            "hidden": 2048,
            "intermediate": 5632,
            "heads": 16,
            "kv_heads": 8,
            "head_dim": 128,
            "vocab": 32000,
            "context": 4096,
            "recommended": True,
        }
    ],
}


def profiles_dir() -> Path:
    return config_dir() / "profiles"


def _community_families() -> set[str]:
    fams: set[str] = set()
    for folder in registry.user_profile_dirs():
        for path in folder.glob("*.yaml"):
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (yaml.YAMLError, OSError):
                continue
            if isinstance(data, dict) and data.get("family"):
                fams.add(str(data["family"]))
    return fams


def list_profiles() -> list[dict[str, Any]]:
    """Every loaded profile (shipped + community), tagged with its source."""
    community = _community_families()
    return [
        {
            "family": family,
            "display_name": profile.display_name,
            "vendor": profile.vendor,
            "modality": profile.modality,
            "primary_category": profile.primary_category,
            "variants": len(profile.variants),
            "source": "community" if family in community else "shipped",
        }
        for family, profile in sorted(registry.load_profiles().items())
    ]


def search_profiles(
    query: str | None = None,
    *,
    modality: str | None = None,
    family: str | None = None,
    category: str | None = None,
) -> list[dict[str, Any]]:
    q = (query or "").strip().lower()
    out = []
    for p in list_profiles():
        if q and q not in f"{p['family']} {p['display_name']} {p['vendor']}".lower():
            continue
        if modality and p["modality"] != modality:
            continue
        if family and p["family"] != family:
            continue
        if category and p["primary_category"] != category:
            continue
        out.append(p)
    return out


def add_profile(source: str | Path, name: str | None = None) -> Path:
    """Validate a profile YAML file and install it into the community profiles dir.

    Raises ``ValidationError``/``ValueError`` when the file does not match the schema, so a
    broken community profile can never shadow a working one.
    """
    path = Path(source).expanduser()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    profile = ModelProfile.model_validate(data)  # raises on an invalid schema
    from brewery_ai.models.moderation import moderate_profile

    verdict = moderate_profile(profile, require_category=True, archive=True, source=path)
    if not verdict.accepted:
        raise ValueError("profile rejected by moderation: " + "; ".join(verdict.reasons))
    family = data.get("family") if isinstance(data, dict) else None
    stem = check_name(name or family or path.stem)
    dest = profiles_dir() / f"{stem}.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    registry.load_profiles.cache_clear()  # so the next list/search sees it
    return dest


def _lint_text(label: str, text: str) -> dict[str, Any]:
    from brewery_ai.models.moderation import validate_profile

    try:
        profile = ModelProfile.model_validate(yaml.safe_load(text) or {})
        verdict = validate_profile(profile, require_category=False)
        return {"profile": label, "ok": verdict.accepted, "error": "; ".join(verdict.reasons) or None, "moderation": verdict.to_dict()}
    except yaml.YAMLError as exc:
        return {"profile": label, "ok": False, "error": f"YAML: {str(exc)[:200]}"}
    except (ValidationError, ValueError) as exc:
        return {"profile": label, "ok": False, "error": str(exc)[:300]}


def lint_profiles() -> list[dict[str, Any]]:
    """Validate every shipped + community profile file against the schema (doctor's lint)."""
    results: list[dict[str, Any]] = []
    for entry in sorted(resources.files(registry.PROFILE_PACKAGE).iterdir(), key=lambda p: p.name):
        if entry.name.endswith(".yaml") and entry.name != "defaults.yaml":
            try:
                results.append(_lint_text(entry.name, entry.read_text(encoding="utf-8")))
            except OSError as exc:
                results.append({"profile": entry.name, "ok": False, "error": str(exc)[:200]})
    for folder in registry.user_profile_dirs():
        for path in sorted(folder.glob("*.yaml")):
            try:
                results.append(_lint_text(path.name, path.read_text(encoding="utf-8")))
            except OSError as exc:
                results.append({"profile": path.name, "ok": False, "error": str(exc)[:200]})
    return results


def template_yaml() -> str:
    """A minimal, schema-valid community profile skeleton (see :data:`TEMPLATE`)."""
    return yaml.safe_dump(TEMPLATE, sort_keys=False, allow_unicode=True)