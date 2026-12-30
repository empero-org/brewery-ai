"""Lightweight pre-training preview ("preprint") manifest."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from brewery_ai.train.checkpoint import add_checkpoint_entry, config_fingerprint, next_version
from brewery_ai.train.config import TrainJob, total_steps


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
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            dir_fd = None
        if dir_fd is not None:
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _dataset_sha256(job: TrainJob, run_dir: Path) -> str | None:
    from brewery_ai.paths import resolve_data_file

    path = resolve_data_file(job, run_dir)
    if path is None:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_preview(job: TrainJob, run_dir: Path, status: Any | None = None, resume: bool = False) -> dict[str, Any]:
    """Write a durable preview manifest and ledger entry without loading model weights."""
    if resume:
        return {"skipped": True, "reason": "resume"}
    run_dir = Path(run_dir)
    created = datetime.now(timezone.utc).isoformat()
    version_id = next_version(run_dir, job.family, job.base_model, major=0, minor=0, start_patch=1)
    config_hash = config_fingerprint(job.model_dump(mode="json"))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "stage": "preview",
        "version_id": version_id,
        "job_id": job.job_id,
        "base_model": job.base_model,
        "family": job.family,
        "method": job.method,
        "objective": job.objective,
        "modality": job.modality,
        "planned_steps": total_steps(job),
        "dataset_sha256": _dataset_sha256(job, run_dir),
        "config_hash": config_hash,
        "created_at": created,
    }
    filename = f"preview-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{uuid4().hex[:6]}.json"
    path = run_dir / "previews" / filename
    _atomic_json(path, manifest)
    try:
        add_checkpoint_entry(
            run_dir,
            version_id,
            0,
            timestamp=created,
            status="preview",
            checkpoint=f"previews/{filename}",
            config_hash=config_hash,
        )
    except Exception:
        path.unlink(missing_ok=True)
        raise
    if status is not None and hasattr(status, "set"):
        status.set(
            state="preview",
            message=f"pre-training preview recorded: {version_id}",
            job_id=job.job_id,
            base_model=job.base_model,
            method=job.method,
            stage="preview",
        )
    return manifest
