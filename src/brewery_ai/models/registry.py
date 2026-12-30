"""Loads the shipped model profiles and answers questions about them."""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Iterable
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from brewery_ai.models.schema import Guidelines, ModelProfile, ResolvedModel, Variant

PROFILE_PACKAGE = "brewery_ai.models.profiles"
log = logging.getLogger("brewery.models")


def _read_yaml(name: str) -> dict[str, Any]:
    text = resources.files(PROFILE_PACKAGE).joinpath(name).read_text(encoding="utf-8")
    return yaml.safe_load(text) or {}


@functools.lru_cache(maxsize=1)
def _defaults() -> dict[str, Any]:
    return _read_yaml("defaults.yaml")


def default_guidelines(modality: str) -> Guidelines:
    data = dict(_defaults().get(modality, {}))
    objectives = data.pop("objectives", None)
    return Guidelines.model_validate(data).merged({"objectives": objectives} if objectives else None)


def user_profile_dirs() -> list[Path]:
    """Extra profile folders: ``$BREWERY_AI_PROFILES`` and ``<config dir>/profiles``."""
    from brewery_ai.paths import config_dir

    dirs: list[Path] = []
    env = os.environ.get("BREWERY_AI_PROFILES")
    if env:
        dirs.extend(Path(p).expanduser() for p in env.split(os.pathsep) if p)
    dirs.append(config_dir() / "profiles")
    return [d for d in dirs if d.is_dir()]


@functools.lru_cache(maxsize=1)
def load_profiles() -> dict[str, ModelProfile]:
    profiles: dict[str, ModelProfile] = {}
    for entry in sorted(resources.files(PROFILE_PACKAGE).iterdir(), key=lambda p: p.name):
        if not entry.name.endswith(".yaml") or entry.name == "defaults.yaml":
            continue
        profile = ModelProfile.model_validate(_read_yaml(entry.name))
        if profile.family in profiles:
            raise ValueError(f"duplicate model family {profile.family}")
        profiles[profile.family] = profile
    for folder in user_profile_dirs():
        for path in sorted(folder.glob("*.yaml")):
            from brewery_ai.models.moderation import ModerationVerdict, archive_profile, moderate_profile

            raw: Any = {}
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                profile = ModelProfile.model_validate(raw)
            except Exception as exc:  # one broken community profile must not break every lookup
                archive_profile(raw if isinstance(raw, dict) else {}, ModerationVerdict(False, [str(exc)]), source=path)
                log.warning("skipping invalid profile %s: %s", path, exc)
                continue
            verdict = moderate_profile(profile, require_category=False, archive=True, source=path)
            if not verdict.accepted:
                log.warning("skipping rejected community profile %s: %s", path, "; ".join(verdict.reasons))
                continue
            for warning in verdict.warnings:
                log.warning("community profile %s: %s", path, warning)
            profiles[profile.family] = profile  # user profiles may replace shipped ones
    return profiles


def snapshot(model: ResolvedModel) -> dict[str, Any]:
    """Everything the worker needs to know about a model, embedded in job.yaml."""
    profile = model.profile.model_dump(mode="json")
    profile["variants"] = [model.variant.model_dump(mode="json")]
    return profile


def from_snapshot(data: dict[str, Any]) -> ResolvedModel:
    profile = ModelProfile.model_validate(data)
    return _resolve(profile, profile.variants[0])


def families() -> list[ModelProfile]:
    return list(load_profiles().values())


def _resolve(profile: ModelProfile, variant: Variant) -> ResolvedModel:
    guidelines = default_guidelines(profile.modality).merged(profile.guidelines).merged(variant.guidelines)
    return ResolvedModel(profile=profile, variant=variant, guidelines=guidelines)


def all_models() -> list[ResolvedModel]:
    return [_resolve(p, v) for p in load_profiles().values() for v in p.variants]


def find_model(model_id: str) -> ResolvedModel | None:
    """Look up a variant by exact Hub id (case-insensitive) or label."""
    needle = model_id.strip().lower()
    for model in all_models():
        if model.id.lower() == needle or model.variant.label.lower() == needle:
            return model
    return None


def get_model(model_id: str) -> ResolvedModel:
    return resolve_model(model_id)


_GENERIC_CACHE: dict[str, ModelProfile] = {}


def clear_generic_cache() -> None:
    """Drop cached generic profiles (tests and long-lived sessions)."""
    _GENERIC_CACHE.clear()


def resolve_model(model_id: str) -> ResolvedModel:
    """Resolve a shipped/community profile, or build a generic one for an unlisted HF model."""
    model = find_model(model_id)
    if model is not None:
        return model
    key = model_id.strip().lower()
    profile = _GENERIC_CACHE.get(key)
    if profile is None:
        from brewery_ai.models.generic import build_generic_profile

        profile = build_generic_profile(model_id.strip())
        _GENERIC_CACHE[key] = profile
    return _resolve(profile, profile.variants[0])


def set_published_in(
    variant: Variant,
    repo_id: str,
    url: str,
    *,
    revision: str | None = None,
    published_at: str | None = None,
) -> Variant:
    """Record a durable publication back-reference on an in-memory variant."""
    variant.published_in = {
        "hub_id": repo_id,
        "url": url,
        "revision": revision,
        "published_at": published_at or datetime.now(timezone.utc).isoformat(),
    }
    return variant


def publications_path(project_root: str | Path) -> Path:
    return Path(project_root) / "publications.json"


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{id(data)}-{datetime.now(timezone.utc).timestamp()}")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
        try:
            descriptor = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(descriptor)
        except OSError:
            pass
        finally:
            os.close(descriptor)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def load_publications(project_root: str | Path) -> dict[str, Any]:
    path = publications_path(project_root)
    if not path.is_file():
        return {"schema_version": 1, "publications": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"publication record is unreadable: {path}: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("publications", {}), dict):
        raise ValueError(f"publication record has an invalid shape: {path}")
    value.setdefault("schema_version", 1)
    value.setdefault("publications", {})
    return value


def get_published_in(project_root: str | Path, variant_id: str) -> dict[str, Any] | None:
    record = load_publications(project_root).get("publications", {}).get(variant_id)
    return dict(record) if isinstance(record, dict) else None


def record_publication(
    project_root: str | Path,
    run_dir: str | Path | None,
    variant_id: str,
    repo_id: str,
    url: str,
    *,
    revision: str | None = None,
    published_at: str | None = None,
) -> dict[str, Any]:
    """Persist a publication back-reference in the project and, when known, the run."""
    record = {
        "hub_id": repo_id,
        "url": url,
        "revision": revision,
        "published_at": published_at or datetime.now(timezone.utc).isoformat(),
    }
    ledger = load_publications(project_root)
    ledger["publications"][variant_id] = record
    _atomic_json(publications_path(project_root), ledger)
    if run_dir is not None:
        _atomic_json(Path(run_dir) / "publication.json", {"schema_version": 1, "variant_id": variant_id, **record})
    return record


def search(
    *,
    modality: str | None = None,
    family: str | None = None,
    category: str | None = None,
    max_params_b: float | None = None,
    kind: str | None = None,
    include_base: bool = True,
) -> list[ResolvedModel]:
    out = []
    for model in all_models():
        v = model.variant
        if modality and model.modality != modality:
            continue
        if family and model.family != family:
            continue
        if category and model.profile.primary_category != category:
            continue
        if max_params_b is not None and v.params_b > max_params_b:
            continue
        if kind and v.kind != kind:
            continue
        if not include_base and v.kind == "base":
            continue
        out.append(model)
    return out


def discover_by_category(category: str) -> list[ModelProfile]:
    """Return shipped/community profiles in one machine-readable category."""
    return [profile for profile in load_profiles().values() if profile.primary_category == category]


def all_profiles_export() -> str:
    """Deterministic machine-readable catalog of every profile and variant."""
    rows = []
    for profile in sorted(load_profiles().values(), key=lambda item: item.family):
        rows.append(
            {
                "family": profile.family,
                "display_name": profile.display_name,
                "vendor": profile.vendor,
                "modality": profile.modality,
                "primary_category": profile.primary_category,
                "summary": profile.summary,
                "license": profile.license.model_dump(mode="json"),
                "variants": [variant.model_dump(mode="json") for variant in profile.variants],
            }
        )
    return json.dumps({"schema_version": 1, "profiles": rows}, indent=2, sort_keys=True)


def summarize(models: Iterable[ResolvedModel]) -> list[dict[str, Any]]:
    """Compact rows for the agent / CLI tables."""
    rows = []
    for m in models:
        v = m.variant
        rows.append(
            {
                "id": v.id,
                "label": v.label,
                "family": m.profile.display_name,
                "primary_category": m.profile.primary_category,
                "modality": m.modality,
                "kind": v.kind,
                "params_b": v.params_b,
                "active_params_b": v.active_params_b,
                "context": v.context,
                "license": m.license.id,
                "gated": v.gated,
                "recommended": v.recommended,
                "publisher": v.publisher or m.profile.vendor,
                "methods": [k for k in ("lora", "qlora", "full") if m.guidelines.for_method(k).allowed],
                "objectives": [o for o in ("sft", "cpt", "dpo", "kto", "orpo", "rm", "grpo") if m.guidelines.objective_allowed(o)],
            }
        )
    return rows
