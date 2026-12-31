"""Checkpoint discovery and state restoration shared by the custom training loops.

A directory containing only ``trainer_state.json`` is not a resumable checkpoint.  In
particular, a crash between creating the directory and saving weights must never make
``latest_checkpoint`` choose it over an older, usable checkpoint.
"""

from __future__ import annotations

import json
import os
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SAFE_SINGLETONS = ("adapter_model.safetensors", "model.safetensors", "pytorch_lora_weights.safetensors")
_BIN_SINGLETONS = ("adapter_model.bin", "pytorch_model.bin", "pytorch_lora_weights.bin")
_SAFE_INDEXES = ("model.safetensors.index.json",)
_BIN_INDEXES = ("pytorch_model.bin.index.json",)


def _safe_file_ok(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as handle:
            return len(handle.keys()) > 0
    except Exception:  # noqa: BLE001 - an unreadable checkpoint is simply incomplete
        return False


def _bin_file_ok(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        import torch

        value = torch.load(path, map_location="cpu", weights_only=True)
        return isinstance(value, dict) and bool(value)
    except Exception:  # noqa: BLE001 - includes truncated and unsupported pickle payloads
        return False


def _index_files(index: Path) -> list[Path] | None:
    """Return the shard paths named by an index, rejecting unsafe or broken references."""
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            return None
        names = set(weight_map.values())
        if any(not isinstance(name, str) or not name for name in names):
            return None
        root = index.parent.resolve()
        files: list[Path] = []
        for name in sorted(names):
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                return None
            path = index.parent / relative
            # Do not let an index escape the checkpoint directory, even through a symlink.
            if root not in path.resolve().parents:
                return None
            files.append(path)
        return files
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _index_ok(index: Path, *, safe: bool) -> bool:
    files = _index_files(index)
    if not files:
        return False
    validator = _safe_file_ok if safe else _bin_file_ok
    return all(validator(path) for path in files)


def has_model_weights(checkpoint: str | Path) -> bool:
    """Whether ``checkpoint`` contains a complete, readable set of model weights."""
    ckpt = Path(checkpoint)
    if not ckpt.is_dir():
        return False
    found = False
    # If more than one representation is present, a broken one must not be hidden by a
    # different valid representation. Normal Trainer/PEFT checkpoints have just one.
    for name in _SAFE_SINGLETONS:
        path = ckpt / name
        if path.exists():
            found = True
            if not _safe_file_ok(path):
                return False
    for name in _BIN_SINGLETONS:
        path = ckpt / name
        if path.exists():
            found = True
            if not _bin_file_ok(path):
                return False
    for name in _SAFE_INDEXES:
        path = ckpt / name
        if path.exists():
            found = True
            if not _index_ok(path, safe=True):
                return False
    for name in _BIN_INDEXES:
        path = ckpt / name
        if path.exists():
            found = True
            if not _index_ok(path, safe=False):
                return False
    return found


def _trainer_state(checkpoint: Path) -> dict[str, Any] | None:
    try:
        value = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            return None
        step = value["global_step"]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            return None
        return value
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _load_state_file(path: Path, kind: str) -> Any:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        if kind != "rng":
            raise
        # Hugging Face Trainer RNG files may contain NumPy arrays, which the
        # weights-only unpickler does not allow by default. These are local
        # training artifacts; use the compatibility loader only for RNG state.
        return torch.load(path, map_location="cpu", weights_only=False)


def _training_state_file_ok(path: Path, kind: str) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        value = _load_state_file(path, kind)
    except Exception:  # noqa: BLE001 - unreadable state is incomplete state
        return False
    if not isinstance(value, dict):
        return False
    if kind == "optimizer":
        return isinstance(value.get("state"), dict) and isinstance(value.get("param_groups"), list) and bool(value["param_groups"])
    if kind == "rng":
        # Custom loops write a "torch" key; Hugging Face Trainer writes "cpu" (and
        # sometimes "cuda") instead. Both are valid Torch RNG payloads.
        return "python" in value and ("torch" in value or "cpu" in value)
    return True


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _fsync_tree(root: Path) -> None:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            try:
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
            except OSError:
                pass
        elif path.is_dir():
            _fsync_directory(path)
    _fsync_directory(root)


def checkpoint_complete(checkpoint: str | Path, *, require_training_state: bool = False) -> bool:
    """Validate the marker, model weights, and (when requested) readable training state."""
    ckpt = Path(checkpoint)
    if not ckpt.is_dir() or _trainer_state(ckpt) is None or not has_model_weights(ckpt):
        return False
    if require_training_state:
        if not _training_state_file_ok(ckpt / "optimizer.pt", "optimizer"):
            return False
        scheduler = ckpt / "scheduler.pt"
        if scheduler.exists() and not _training_state_file_ok(scheduler, "scheduler"):
            return False
        rng_files = [path for path in (ckpt / "rng_state.pth", ckpt / "rng_state.pt") if path.exists()]
        if not rng_files or not all(_training_state_file_ok(path, "rng") for path in rng_files):
            return False
    return True


def latest_checkpoint(run_dir: str | Path, *, require_training_state: bool = False) -> str | None:
    """Newest complete numeric checkpoint, or ``None`` if there is no usable one."""
    root = Path(run_dir) / "checkpoints"
    candidates: list[tuple[int, Path]] = []
    for path in root.glob("checkpoint-*"):
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if checkpoint_complete(path, require_training_state=require_training_state):
            candidates.append((step, path))
    if not candidates:
        return None
    return str(max(candidates, key=lambda item: item[0])[1])


_VERSION_RE = re.compile(r"^(?P<profile>[^:]+):(?P<base>.+)@(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")


def checkpoint_version_id(profile: str, base: str, major: int = 1, minor: int = 0, patch: int = 0) -> str:
    """Build a stable ``profile:base@N.n.n`` checkpoint version identifier."""
    if not profile or not base:
        raise ValueError("checkpoint version needs a profile and base model")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (major, minor, patch)):
        raise ValueError("checkpoint version components must be non-negative integers")
    return f"{profile}:{base}@{major}.{minor}.{patch}"


def config_fingerprint(config: Any) -> str:
    """Short stable fingerprint for a checkpoint's run configuration."""
    import hashlib

    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def ledger_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "checkpoints" / "ledger.json"


def load_ledger(run_dir: str | Path) -> dict[str, Any] | None:
    """Read a run's checkpoint ledger; ``None`` means no ledger yet."""
    path = ledger_path(run_dir)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"checkpoint ledger is unreadable: {path}: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("versions", {}), dict):
        raise ValueError(f"checkpoint ledger has an invalid shape: {path}")
    value.setdefault("schema_version", 1)
    value.setdefault("versions", {})
    return value


def save_ledger(run_dir: str | Path, ledger: dict[str, Any]) -> None:
    """Atomically write and fsync a checkpoint ledger."""
    path = ledger_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    ledger = {"schema_version": int(ledger.get("schema_version", 1)), **ledger}
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{random.randrange(1 << 30)}")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(ledger, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
        _fsync_directory(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def get_current_version(run_dir: str | Path) -> str | None:
    ledger = load_ledger(run_dir)
    if not ledger:
        return None
    current = ledger.get("current")
    return current if isinstance(current, str) and current else None


def get_checkpoint_history(run_dir: str | Path) -> list[dict[str, Any]]:
    ledger = load_ledger(run_dir)
    if not ledger:
        return []
    versions = ledger.get("versions", {})
    entries: list[dict[str, Any]] = []
    for version_id, entry in versions.items():
        if not isinstance(entry, dict):
            continue
        row = dict(entry)
        row["version_id"] = version_id
        entries.append(row)
    entries.sort(key=lambda row: (row.get("step") if isinstance(row.get("step"), int) else -1, str(row["version_id"])))
    return entries


def find_version_for_checkpoint(run_dir: str | Path, checkpoint: str) -> str | None:
    ledger = load_ledger(run_dir)
    if not ledger:
        return None
    for version_id, entry in ledger.get("versions", {}).items():
        if isinstance(entry, dict) and entry.get("checkpoint") == checkpoint:
            return str(version_id)
    return None


def next_version(run_dir: str | Path, profile: str, base: str, *, major: int = 1, minor: int = 0, start_patch: int = 0) -> str:
    """Return the next unused patch version for ``profile:base@major.minor.patch``."""
    ledger = load_ledger(run_dir) or {"versions": {}}
    highest = int(start_patch) - 1
    for version_id in ledger.get("versions", {}):
        match = _VERSION_RE.match(str(version_id))
        if not match or match.group("profile") != profile or match.group("base") != base:
            continue
        if int(match.group("major")) != major or int(match.group("minor")) != minor:
            continue
        highest = max(highest, int(match.group("patch")))
    return checkpoint_version_id(profile, base, major, minor, highest + 1)


def version_for_checkpoint(run_dir: str | Path, profile: str, base: str, checkpoint: str) -> str:
    """Reuse a checkpoint's version on resume, or allocate the next version."""
    existing = find_version_for_checkpoint(run_dir, checkpoint)
    return existing if existing is not None else next_version(run_dir, profile, base)


def add_checkpoint_entry(
    run_dir: str | Path,
    version_id: str,
    step: int,
    *,
    timestamp: str | None = None,
    status: str = "running",
    checkpoint: str | None = None,
    config_hash: str | None = None,
) -> None:
    """Record or update one version in the run's checkpoint ledger."""
    ledger = load_ledger(run_dir) or {"schema_version": 1, "versions": {}}
    versions = ledger.setdefault("versions", {})
    existing = versions.get(version_id) if isinstance(versions.get(version_id), dict) else {}
    entry = dict(existing)
    entry["step"] = int(step)
    entry["created_at"] = timestamp or entry.get("created_at") or datetime.now(timezone.utc).isoformat()
    entry["status"] = status
    if checkpoint is not None:
        entry["checkpoint"] = checkpoint
    if config_hash is not None:
        entry["config_hash"] = config_hash
    versions[version_id] = entry
    save_ledger(run_dir, ledger)


def set_current_version(run_dir: str | Path, version_id: str) -> None:
    """Pin the current/recommended version for a run."""
    ledger = load_ledger(run_dir) or {"schema_version": 1, "versions": {}}
    if version_id not in ledger.get("versions", {}):
        raise ValueError(f"unknown checkpoint version: {version_id}")
    ledger["current"] = version_id
    save_ledger(run_dir, ledger)


def promote_to_released(run_dir: str | Path, version_id: str) -> bool:
    """Mark a version released and current so pruning never removes it."""
    ledger = load_ledger(run_dir)
    if not ledger or version_id not in ledger.get("versions", {}):
        return False
    ledger["versions"][version_id]["status"] = "released"
    ledger["current"] = version_id
    save_ledger(run_dir, ledger)
    return True


def _load_safe_index(index: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    files = _index_files(index)
    if files is None:
        raise ValueError(f"invalid checkpoint shard index: {index}")
    state: dict[str, Any] = {}
    for path in files:
        for key, value in load_file(str(path)).items():
            if key in state:
                raise ValueError(f"duplicate tensor {key!r} in {index}")
            state[key] = value
    if not state:
        raise ValueError(f"checkpoint shard index contains no tensors: {index}")
    return state


def _load_bin_index(index: Path) -> dict[str, Any]:
    import torch

    files = _index_files(index)
    if files is None:
        raise ValueError(f"invalid checkpoint shard index: {index}")
    state: dict[str, Any] = {}
    for path in files:
        value = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(value, dict):
            raise ValueError(f"invalid PyTorch checkpoint shard: {path}")
        for key, tensor in value.items():
            if key in state:
                raise ValueError(f"duplicate tensor {key!r} in {index}")
            state[key] = tensor
    if not state:
        raise ValueError(f"checkpoint shard index contains no tensors: {index}")
    return state


def _checkpoint_weights(checkpoint: Path) -> tuple[str, dict[str, Any]]:
    import torch
    from safetensors.torch import load_file

    adapter = checkpoint / "adapter_model.safetensors"
    if adapter.is_file():
        return "adapter", load_file(str(adapter))
    model = checkpoint / "model.safetensors"
    if model.is_file():
        return "full", load_file(str(model))
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        return "full", _load_safe_index(index)
    for name in _BIN_SINGLETONS:
        path = checkpoint / name
        if path.is_file():
            value = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(value, dict):
                raise ValueError(f"invalid PyTorch checkpoint: {path}")
            return ("adapter" if name.startswith("adapter") else "full"), value
    for name in _BIN_INDEXES:
        path = checkpoint / name
        if path.is_file():
            return "full", _load_bin_index(path)
    raise FileNotFoundError(f"no readable model weights in {checkpoint}")


def load_model_checkpoint(model: Any, checkpoint: str | Path) -> None:
    """Restore adapter or full-model weights, including sharded and compiled models."""
    kind, state = _checkpoint_weights(Path(checkpoint))
    if kind == "adapter" and hasattr(model, "peft_config"):
        import torch
        from peft import set_peft_model_state_dict

        result = set_peft_model_state_dict(model, state)
        unexpected = getattr(result, "unexpected_keys", None)
        if unexpected:
            raise ValueError(f"checkpoint adapter contains unexpected tensors: {unexpected}")
        # PEFT also reports untouched base-model weights as missing. Validate the
        # adapter itself: every checkpoint tensor must be present and equal after
        # loading, rather than treating those normal base entries as a failure.
        getter = getattr(model, "get_peft_model_state_dict", None)
        if callable(getter):
            current = getter()
        else:
            from peft.utils import get_peft_model_state_dict

            current = get_peft_model_state_dict(model)
        missing_adapter = [key for key in state if key not in current]
        if missing_adapter:
            raise ValueError(f"checkpoint adapter does not match the model; missing={missing_adapter[:5]}")
        for key, value in state.items():
            if not torch.equal(current[key].detach().cpu(), value.detach().cpu()):
                raise ValueError(f"checkpoint adapter tensor {key!r} did not restore exactly")
        return
    # torch.compile prefixes parameter names with _orig_mod. The checkpoint itself is
    # always saved from the unwrapped module, so add that prefix only when necessary.
    target_state = model.state_dict()
    target_keys = set(target_state)
    if target_keys and all(str(key).startswith("_orig_mod.") for key in target_keys):
        if not all(str(key).startswith("_orig_mod.") for key in state):
            state = {f"_orig_mod.{key}": value for key, value in state.items()}
    # save_pretrained omits one side of tied weights (for example lm_head.weight
    # when it is tied to model.embed_tokens.weight). Restore that alias explicitly;
    # any other missing or unexpected tensor is a real checkpoint mismatch.
    missing_tensors = set(target_keys) - set(state)
    unexpected_tensors = set(state) - set(target_keys)
    if unexpected_tensors:
        raise ValueError(f"checkpoint contains unexpected model tensors: {sorted(unexpected_tensors)[:5]}")
    tied = getattr(model, "_tied_weights_keys", None) or {}
    if not isinstance(tied, dict):
        tied = {}
    for key in missing_tensors:
        plain_key = str(key).removeprefix("_orig_mod.")
        tied_to = tied.get(plain_key) or tied.get(str(key))
        source = tied_to if tied_to in state else (f"_orig_mod.{tied_to}" if tied_to and f"_orig_mod.{tied_to}" in state else None)
        if source is None:
            raise ValueError(f"checkpoint is missing model tensor {key!r}")
        state[key] = state[source]
    model.load_state_dict(state, strict=True)


def save_custom_checkpoint(
    model: Any,
    tok: Any,
    run_dir: Path,
    step: int,
    *,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    sampler: dict[str, Any] | None = None,
    prompt_sha256: str | None = None,
    rollouts: int | None = None,
    extra_state: dict[str, Any] | None = None,
    profile_version: str | None = None,
    version_profile: str | None = None,
    version_base: str | None = None,
    timestamp: str | None = None,
    config_hash: str | None = None,
) -> None:
    """Atomically save a custom loop's weights and exact resume state."""
    import shutil
    import tempfile
    from uuid import uuid4

    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoints / f"checkpoint-{step}"
    version_id = profile_version
    if version_id is None and version_profile and version_base:
        version_id = version_for_checkpoint(run_dir, version_profile, version_base, ckpt.name)
    staging = Path(tempfile.mkdtemp(prefix=f".checkpoint-{step}.tmp-", dir=checkpoints))
    backup: Path | None = None
    try:
        model.save_pretrained(str(staging))
        tok.save_pretrained(str(staging))
        if optimizer is not None:
            save_training_state(staging, optimizer, scheduler)
        state = {
            "global_step": step,
            "sampler": sampler or {},
            "prompt_sha256": prompt_sha256,
            "rollouts": rollouts,
            **(extra_state or {}),
        }
        if version_id is not None:
            state["version_id"] = version_id
        # The completion marker is the last file written.
        (staging / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
        _fsync_tree(staging)
        if ckpt.exists():
            backup = ckpt.with_name(f".{ckpt.name}.backup-{uuid4().hex}")
            ckpt.rename(backup)
        staging.rename(ckpt)
        _fsync_directory(checkpoints)
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
            backup = None
        if version_id is not None:
            add_checkpoint_entry(
                run_dir, version_id, step, timestamp=timestamp, status="running",
                checkpoint=ckpt.name, config_hash=config_hash,
            )
            if get_current_version(run_dir) is None:
                set_current_version(run_dir, version_id)
    except Exception:
        if backup is not None and not ckpt.exists():
            backup.rename(ckpt)
            backup = None
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def prune_checkpoints(run_dir: str | Path, limit: int | None) -> None:
    """Keep the newest numeric checkpoints; zero or None means unlimited."""
    import logging
    import shutil

    if limit is None or limit <= 0:
        return
    candidates: list[tuple[int, Path]] = []
    for path in (Path(run_dir) / "checkpoints").glob("checkpoint-*"):
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if path.is_dir():
            candidates.append((step, path))
    protected_steps: set[int] = set()
    try:
        ledger = load_ledger(run_dir)
    except ValueError as exc:
        logging.getLogger("brewery.checkpoint").warning("not pruning because the checkpoint ledger is unreadable: %s", exc)
        return
    if ledger:
        current = ledger.get("current")
        for version_id, entry in ledger.get("versions", {}).items():
            if not isinstance(entry, dict):
                continue
            if version_id == current or entry.get("status") == "released":
                protected_step = entry.get("step")
                if isinstance(protected_step, int):
                    protected_steps.add(protected_step)
    candidates = [(step, path) for step, path in candidates if step not in protected_steps]
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _step, path in candidates[limit:]:
        try:
            shutil.rmtree(path)
        except OSError as exc:
            logging.getLogger("brewery.checkpoint").warning("could not prune old checkpoint %s: %s", path, exc)


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, CPU Torch, and available CUDA RNG states."""
    import torch

    python_state = random.getstate()
    state: dict[str, Any] = {
        "python": [list(python_state[1]), python_state[2]],
        "python_version": python_state[0],
        "torch": torch.get_rng_state(),
        "cuda": [tensor.cpu() for tensor in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }
    try:
        import numpy as np

        name, keys, position, has_gauss, cached = np.random.get_state()
        state["numpy"] = {
            "name": str(name),
            "keys": np.asarray(keys).tolist(),
            "position": int(position),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        }
    except ImportError:
        pass
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    import torch

    if "python_version" in state:
        random.setstate((int(state["python_version"]), tuple(state["python"][0]), state["python"][1]))
    else:
        # Hugging Face Trainer stores Python's state as (version, internal, gauss).
        version, internal, gauss = state["python"]
        random.setstate((int(version), tuple(internal), gauss))
    torch_state = state.get("torch")
    if torch_state is None:
        torch_state = state.get("cpu")
    if torch_state is not None:
        torch.set_rng_state(torch_state.cpu())
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([tensor.cpu() for tensor in state["cuda"]])
    saved_numpy = state.get("numpy")
    if saved_numpy:
        import numpy as np

        if isinstance(saved_numpy, dict):
            np.random.set_state(
                (
                    saved_numpy["name"],
                    np.asarray(saved_numpy["keys"], dtype=np.uint32),
                    int(saved_numpy["position"]),
                    int(saved_numpy["has_gauss"]),
                    float(saved_numpy["cached_gaussian"]),
                )
            )
        else:
            # Hugging Face Trainer stores NumPy's state as a tuple.
            name, keys, position, has_gauss, cached_gaussian = saved_numpy
            np.random.set_state((name, np.asarray(keys, dtype=np.uint32), int(position), int(has_gauss), float(cached_gaussian)))


def save_training_state(checkpoint: Path, optimizer: Any, scheduler: Any | None = None) -> None:
    """Write the exact optimizer, scheduler, and RNG state into a staging directory."""
    import torch

    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    if scheduler is not None:
        torch.save(scheduler.state_dict(), checkpoint / "scheduler.pt")
    torch.save(capture_rng_state(), checkpoint / "rng_state.pth")


def load_training_state(checkpoint: str | Path, optimizer: Any, scheduler: Any | None = None) -> None:
    """Restore state saved by :func:`save_training_state`; never silently start fresh."""
    import torch

    ckpt = Path(checkpoint)
    optimizer_path = ckpt / "optimizer.pt"
    scheduler_path = ckpt / "scheduler.pt"
    rng_path = ckpt / "rng_state.pth"
    if not rng_path.is_file():
        rng_path = ckpt / "rng_state.pt"
    missing = [str(path) for path in (optimizer_path, scheduler_path if scheduler is not None else None, rng_path) if path is not None and not path.is_file()]
    if missing:
        raise FileNotFoundError(f"checkpoint is missing exact-resume state: {', '.join(missing)}")
    optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu", weights_only=True))
    if scheduler is not None:
        scheduler.load_state_dict(torch.load(scheduler_path, map_location="cpu", weights_only=True))
    restore_rng_state(_load_state_file(rng_path, "rng"))
