"""Community profile moderation and auditable proposal archive."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from brewery_ai.models.schema import ModelProfile
from brewery_ai.paths import config_dir

CATEGORIES = frozenset(
    {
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
)


@dataclass
class ModerationVerdict:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"accepted": self.accepted, "reasons": list(self.reasons), "warnings": list(self.warnings)}


def validate_profile(profile: ModelProfile, *, require_category: bool = True) -> ModerationVerdict:
    """Apply topicality, quality, and scholarly-value checks to a community profile."""
    reasons: list[str] = []
    warnings: list[str] = []
    if not profile.primary_category:
        if require_category:
            reasons.append("primary_category is required")
        else:
            warnings.append("legacy profile has no primary_category")
    elif profile.primary_category not in CATEGORIES:
        reasons.append(f"unknown primary_category {profile.primary_category!r}")
    if not profile.summary.strip():
        reasons.append("summary is required")
    if not profile.display_name.strip() or not profile.vendor.strip():
        reasons.append("display_name and vendor are required")
    if not profile.variants:
        reasons.append("at least one variant is required")
    if not profile.license.id.strip() or not profile.license.name.strip() or not profile.license.url.strip():
        reasons.append("license id, name, and url are required")
    if not profile.guidelines and not profile.pipeline:
        if require_category:
            reasons.append("guidelines or pipeline metadata is required")
        else:
            warnings.append("legacy profile has no guidelines or pipeline metadata")
    if profile.modality == "text" and not profile.chat_format:
        reasons.append("text profiles need a chat_format")
    if "default" not in profile.lora_targets:
        reasons.append("lora_targets.default is required")
    return ModerationVerdict(accepted=not reasons, reasons=reasons, warnings=warnings)


def archive_dir() -> Path:
    return config_dir() / "profile-archive"


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid4().hex}")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def archive_profile(
    profile: ModelProfile | dict[str, Any],
    verdict: ModerationVerdict,
    *,
    source: str | Path | None = None,
) -> Path:
    """Archive a proposed community profile once per content hash."""
    data = profile.model_dump(mode="json") if isinstance(profile, ModelProfile) else dict(profile)
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    family = re.sub(r"[^A-Za-z0-9._-]+", "_", str(data.get("family") or "unknown")).strip("._")
    if not family or family in (".", ".."):
        family = "unknown"
    folder = archive_dir() / family
    existing = sorted(folder.glob(f"*-{digest[:12]}.json"))
    if existing:
        return existing[0]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"{timestamp}-{digest[:12]}.json"
    _atomic_json(
        path,
        {
            "schema_version": 1,
            "archived_at": datetime.now(timezone.utc).isoformat(),
            "accepted": verdict.accepted,
            "reasons": list(verdict.reasons),
            "warnings": list(verdict.warnings),
            "source": str(source) if source is not None else None,
            "profile": data,
        },
    )
    return path


def moderate_profile(
    profile: ModelProfile,
    *,
    require_category: bool = True,
    archive: bool = False,
    source: str | Path | None = None,
) -> ModerationVerdict:
    verdict = validate_profile(profile, require_category=require_category)
    if archive:
        archive_profile(profile, verdict, source=source)
    return verdict
