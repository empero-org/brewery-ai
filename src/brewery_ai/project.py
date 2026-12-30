"""A Brewery project: one folder per model being brewed.

::

    my-pirate-bot/
      brewery.yaml        project state (what the agent knows and decided)
      data/                ETF datasets (.jsonl) + their manifests (.meta.json)
      runs/<job_id>/       training runs (job.yaml, data copy, logs, adapters)
      export/<name>/       bottled models ready for the Hub
      .brewery/           conversation history for resuming
"""

from __future__ import annotations

import datetime as _dt
import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from brewery_ai import __version__
from brewery_ai.paths import PROJECT_FILE, SESSION_DIR, _replace_with_retry, migrate_project, project_lock

PHASES = ("welcome", "goal", "compute", "model", "data", "config", "train", "evaluate", "package", "publish", "done")


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


class ComputeState(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: str | None = None  # local | ssh
    ssh: dict[str, Any] | None = None
    provider: str | None = None
    remote_root: str | None = None
    prepared: bool = False
    hardware: dict[str, Any] | None = None


class DatasetEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    path: str
    kind: str = "trace"
    records: int = 0
    sources: list[dict[str, Any]] = Field(default_factory=list)
    synthetic: bool = False
    created: str = Field(default_factory=_now)


class ProjectState(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    created: str = Field(default_factory=_now)
    brewery_version: str = Field(default=__version__, validation_alias=AliasChoices("brewery_version", "homebrew_version"))
    level: str | None = None
    phase: str = "welcome"
    goal: str | None = None
    modality: str | None = None
    notes: list[str] = Field(default_factory=list)
    compute: ComputeState = Field(default_factory=ComputeState)
    base_model: str | None = None
    datasets: dict[str, DatasetEntry] = Field(default_factory=dict)
    training_sets: dict[str, dict[str, Any]] = Field(default_factory=dict)  # name -> train/eval paths, counts, kind, token stats
    drafts: dict[str, dict[str, Any]] = Field(default_factory=dict)  # job_id -> TrainJob dump (not started yet)
    regime: list[dict[str, Any]] = Field(default_factory=list)  # planned stages: {"objective", "training_set", "status", "job_id"}
    jobs: list[dict[str, Any]] = Field(default_factory=list)
    exports: list[dict[str, Any]] = Field(default_factory=list)
    uploads: list[dict[str, Any]] = Field(default_factory=list)
    synthetic_terms_ack: bool = False
    trust_remote_code_ack: bool = False  # one-time confirm before launching a remote-code (trust_remote_code) model


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-._")
    return slug[:64] or "my-brew"


def _read_state_file(root: Path):
    """The raw state dict on disk, or None when the file is missing/unreadable."""
    path = Path(root) / PROJECT_FILE
    if not path.exists():
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


# list fields whose entries are keyed by a field; a concurrent append on each side is merged, not lost
_KEYED_LISTS = {
    "jobs": "job_id",
    "exports": "job_id",
    "uploads": "job_id",
}


def _item_key(field: str, item: Any) -> str:
    key = _KEYED_LISTS.get(field)
    if key and isinstance(item, dict):
        return str(item.get(key, ""))
    return repr(item)


def _merge_list(field: str, base: list[Any], mine: list[Any], disk: list[Any]) -> list[Any]:
    """Union of two lists changed on both sides, keyed when possible.

    An entry we changed (ours differs from base) wins over the other side's copy; an entry we did
    not change keeps whatever is on disk, so an update by one process and an append by another
    both survive.
    """
    base_by_key = {_item_key(field, i): i for i in base}
    out: list[Any] = []
    seen: set[str] = set()
    for item in disk:  # keep the other side's order and changes
        k = _item_key(field, item)
        if k not in seen:
            out.append(item)
            seen.add(k)
    for item in mine:
        k = _item_key(field, item)
        if k not in seen:
            out.append(item)  # an entry only we added
            seen.add(k)
        elif base_by_key.get(k) != item:
            out = [item if _item_key(field, i) == k else i for i in out]  # we changed it: ours wins
    return out

def _merge_dict(base: dict[str, Any], mine: dict[str, Any], disk: dict[str, Any]) -> dict[str, Any]:
    """Key-wise merge of a mapping changed on both sides (ours wins where both changed the same key)."""
    out = dict(disk)
    for k, v in mine.items():
        if k not in base or base.get(k) != v:
            out[k] = v
    return out


def merge_state(base: dict[str, Any], mine: dict[str, Any], disk: dict[str, Any]) -> dict[str, Any]:
    """Three-way merge of project state: a field we did not change takes the value on disk,
    a field we changed keeps ours; when both changed it, lists are unioned by key and
    mappings merged key-wise. Unknown keys are kept from whichever side has them."""
    out: dict[str, Any] = {}
    for k in dict.fromkeys([*disk.keys(), *mine.keys(), *base.keys()]):
        b, m, d = base.get(k), mine.get(k), disk.get(k)
        if m == b:
            out[k] = d
        elif d == b:
            out[k] = m
        elif isinstance(m, list) and isinstance(d, list) and isinstance(b, list):
            out[k] = _merge_list(k, b, m, d)
        elif isinstance(m, dict) and isinstance(d, dict) and isinstance(b, dict):
            out[k] = _merge_dict(b, m, d)
        else:
            out[k] = m  # both changed a scalar: ours wins
    return out


class Project:
    def __init__(self, root: Path, state: ProjectState):
        self.root = root
        self.state = state
        self._base = state.model_dump(mode="json")  # what disk held when we last read/wrote it

    # -- persistence ---------------------------------------------------------

    @classmethod
    def create(cls, root, name=None):
        root = Path(root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        if (root / PROJECT_FILE).exists():
            return cls.load(root)
        project = cls(root, ProjectState(name=name or root.name))
        for sub in ("data", "runs", "export", SESSION_DIR):
            (root / sub).mkdir(exist_ok=True)
        project.save()
        return project

    @classmethod
    def load(cls, root):
        root = Path(root).expanduser().resolve()
        migrate_project(root)
        with project_lock(root):
            data = _read_state_file(root) or {}
        return cls(root, ProjectState.model_validate(data))

    def save(self):
        """Write the state, merging with whatever another Brewery process wrote meanwhile.

        The lock serialises writers; the three-way merge (base = what we last read, mine = our
        in-memory state, disk = what is there now) keeps the other side's changes to fields we
        did not touch, so a REPL and a `brewery watch` on one project no longer lose each other's updates.
        """
        with project_lock(self.root):
            disk = _read_state_file(self.root)
            if disk is not None and disk != self._base:
                merged = merge_state(self._base, self.state.model_dump(mode="json"), disk)
                try:
                    self._apply(ProjectState.model_validate(merged))
                except Exception:  # a merge that does not validate: keep our own state, never drop it
                    pass
            data = self.state.model_dump(mode="json")
            path = self.root / PROJECT_FILE
            tmp = path.with_name(path.name + f".{os.getpid()}.tmp")  # per-process: two sessions must not race on one temp file
            header = "# Brewery project state. Edited by the Brewery agent; safe to read, careful when editing.\n"
            tmp.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
            _replace_with_retry(tmp, path)
            self._base = data

    def _apply(self, other):
        """Copy ``other`` into our state object in place (callers hold a reference to it)."""
        for name in ProjectState.model_fields:
            setattr(self.state, name, getattr(other, name))

    # -- paths ---------------------------------------------------------------

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def export_dir(self) -> Path:
        return self.root / "export"

    @property
    def session_dir(self) -> Path:
        path = self.root / SESSION_DIR
        path.mkdir(exist_ok=True)
        return path

    def rel(self, path: str | Path) -> str:
        path = Path(path).expanduser().resolve()
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    def abs(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        return p if p.is_absolute() else self.root / p

    # -- helpers -------------------------------------------------------------

    def job(self, job_id: str | None = None) -> dict[str, Any] | None:
        if not self.state.jobs:
            return None
        if job_id is None:
            return self.state.jobs[-1]
        return next((j for j in self.state.jobs if j["job_id"] == job_id), None)

    def update_job(self, job_id: str, **fields: Any) -> None:
        job = self.job(job_id)
        if job is not None:
            job.update(fields)
            self.save()

    def summary(self) -> dict[str, Any]:
        """Compact state for the agent's context (keeps tokens low)."""
        s = self.state
        out: dict[str, Any] = {
            "project": s.name,
            "phase": s.phase,
            "level": s.level,
            "goal": s.goal,
            "modality": s.modality,
            "base_model": s.base_model,
            "compute": {k: v for k, v in s.compute.model_dump().items() if v not in (None, False, {}) and k != "hardware"},
            "datasets": {k: {"path": v.path, "records": v.records, "kind": v.kind, "synthetic": v.synthetic} for k, v in s.datasets.items()},
            "training_sets": {k: {kk: v.get(kk) for kk in ("kind", "num_train", "num_eval", "objectives")} for k, v in s.training_sets.items()},
        }
        if s.compute.hardware:
            hw = s.compute.hardware
            out["compute"]["gpus"] = [f"{g.get('name')} ({g.get('vram_gb')} GB)" for g in hw.get("gpus", [])] or "none"
        if s.drafts:
            out["drafts"] = [
                {"job_id": d.get("job_id"), "objective": d.get("objective"), "method": d.get("method"), "init_from": (d.get("init_from") or {}).get("job_id")}
                for d in list(s.drafts.values())[-4:]
            ]
        if s.regime:
            out["regime"] = s.regime
        if s.jobs:
            out["jobs"] = [{k: j.get(k) for k in ("job_id", "state", "objective", "method", "target")} for j in s.jobs[-4:]]
        if s.exports:
            out["exports"] = s.exports[-2:]
        if s.uploads:
            out["uploads"] = s.uploads[-2:]
        if s.notes:
            out["notes"] = s.notes[-10:]
        return {k: v for k, v in out.items() if v not in (None, {}, [])}
