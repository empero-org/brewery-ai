"""Bottling: turn a finished run into a publishable folder and push it (worker side).

Runs wherever the run lives (laptop or rented GPU box), so a 16 GB merged model
never has to travel over a home internet connection.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
from fnmatch import fnmatch
from pathlib import Path
from typing import Any
from uuid import uuid4

from brewery_ai.train.config import TrainJob

log = logging.getLogger(__name__)

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
EMBEDDING_FILES = ("embedding_config.json",)  # pooling / normalize / temperature / target_modules of an embedding adapter
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
)

# Checkpoint folders also contain optimizer, scheduler and RNG state. Those files are
# needed for resume, but must never become part of a shareable model export.
FULL_MODEL_FILES = {
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "model_index.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    *TOKENIZER_FILES,
    "added_tokens.json",
    "spiece.model",
    "sentencepiece.bpe.model",
}
FULL_MODEL_PATTERNS = ("model-*.safetensors", "pytorch_model-*.bin")
IMAGE_LORA_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "pytorch_lora_weights.safetensors",
    "pytorch_lora_weights.bin",
    *TOKENIZER_FILES,
}


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _dir_size_gb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1024**3, 3)


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif os.path.lexists(path):
        path.unlink()


def _validate_export_destination(run_dir: Path, out_dir: Path, final: Path) -> None:
    """Never let an export replace its source run or one of its input folders."""
    run = run_dir.resolve()
    out = out_dir.resolve()
    source = final.resolve()
    if out == run or out in run.parents:
        raise ValueError(f"export destination {out_dir} would replace the run directory {run_dir}")
    if out == source or out in source.parents or source in out.parents:
        raise ValueError(f"export destination {out_dir} overlaps the model input {final}")
    for name in ("checkpoints", "samples"):
        input_dir = (run_dir / name).resolve()
        if input_dir.exists() and (out == input_dir or out in input_dir.parents or input_dir in out.parents):
            raise ValueError(f"export destination {out_dir} overlaps the run input {input_dir}")
    if out == Path(out.anchor).resolve() or out == Path.home().resolve():
        raise ValueError(f"refusing to replace the filesystem root or home directory: {out_dir}")
    if out_dir.exists() and os.path.ismount(out_dir):
        raise ValueError(f"refusing to replace a mounted export directory: {out_dir}")


def _install_export(staging: Path, destination: Path) -> None:
    """Install a staged directory, restoring the old export if the swap fails."""
    backup: Path | None = None
    if os.path.lexists(destination):
        backup = destination.with_name(f".{destination.name}.backup-{uuid4().hex}")
        destination.rename(backup)
    try:
        staging.rename(destination)
    except Exception:
        if backup is not None and not os.path.lexists(destination):
            backup.rename(destination)
        raise
    if backup is not None:
        _remove_path(backup)


def copy_license_files(model_id: str, names: list[str], out_dir: Path, missing: list[str] | None = None) -> list[str]:
    """Copy the licence files the base model's licence requires into ``out_dir``.

    A derivative that ships without its base model's licence is a licence problem, not
    a cosmetic one, so a file that could not be fetched is recorded in ``missing`` (and
    in the export report) rather than only in the log.
    """
    copied: list[str] = []
    if not names:
        return copied
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        if missing is not None:
            missing.extend(names)
        return copied
    for name in names:
        try:
            path = hf_hub_download(model_id, name, token=os.environ.get("HF_TOKEN"))
        except Exception as exc:  # noqa: BLE001 - optional file, keep the rest of the export
            log.warning("could not fetch licence file %s from %s: %s", name, model_id, exc)
            if missing is not None:
                missing.append(name)
            continue
        _copy(Path(path), out_dir / name)
        copied.append(name)
    return copied


def _normalize_base_name(value: Any) -> str:
    return str(value or "").strip().rstrip("/").lower()


def audit_adapter(adapter_dir: str | Path, *, expected_base: str | None = None, min_delta_norm: float = 1e-6) -> dict[str, Any]:
    """Audit a LoRA adapter before merge/export: declared base and non-trivial delta."""
    adapter_dir = Path(adapter_dir)
    errors: list[str] = []
    warnings: list[str] = []
    config_path = adapter_dir / "adapter_config.json"
    config: dict[str, Any] = {}
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"adapter_config.json is unreadable: {exc}")
    else:
        errors.append("adapter_config.json is missing")
    declared = config.get("base_model_name_or_path") if isinstance(config, dict) else None
    base_match: bool | None = None
    if expected_base and declared:
        base_match = _normalize_base_name(declared) == _normalize_base_name(expected_base)
        if not base_match:
            errors.append(f"adapter declares base {declared!r}, expected {expected_base!r}")
    elif expected_base and not declared:
        warnings.append("adapter_config.json does not declare base_model_name_or_path")
    tensors: dict[str, Any] = {}
    safe_path = adapter_dir / "adapter_model.safetensors"
    bin_path = adapter_dir / "adapter_model.bin"
    try:
        if safe_path.is_file():
            from safetensors.torch import load_file

            tensors = load_file(str(safe_path))
        elif bin_path.is_file():
            import torch

            tensors = torch.load(bin_path, map_location="cpu", weights_only=True)
        else:
            errors.append("adapter weights are missing (adapter_model.safetensors or adapter_model.bin)")
    except Exception as exc:  # noqa: BLE001 - report a corrupt adapter, do not crash the audit
        errors.append(f"adapter weights are unreadable: {exc}")
    delta_norm = 0.0
    for value in tensors.values():
        try:
            delta_norm += float(value.float().pow(2).sum().item())
        except Exception:  # noqa: BLE001 - non-tensor entries are ignored
            continue
    delta_norm = delta_norm ** 0.5
    non_trivial = delta_norm > min_delta_norm
    if tensors and not non_trivial:
        errors.append(f"adapter delta norm {delta_norm:.6g} is below {min_delta_norm:.6g}")
    return {
        "adapter_dir": str(adapter_dir),
        "declared_base": declared,
        "expected_base": expected_base,
        "base_model_match": base_match,
        "tensor_count": len(tensors),
        "delta_norm": round(delta_norm, 8),
        "non_trivial_delta": non_trivial,
        "errors": errors,
        "warnings": warnings,
        "accepted": not errors,
    }


def _merge_image(info: Any, adapter_dir: Path, out_dir: Path) -> None:
    """Fuse an image LoRA into the base pipeline and save the merged standalone model.

    SDXL only for now: the result is a full diffusers pipeline folder (UNet with the LoRA baked in,
    plus VAE, both text encoders, scheduler and tokenizers) - what diffusers/ComfyUI users expect.
    Other image families keep exporting their adapter until a merged path is verified for them.
    """
    import torch

    if info.profile.pipeline.get("kind", "qwen_image_21") != "sdxl":
        raise ValueError("merged image export is implemented for SDXL only; other image families export their adapter folder")
    import diffusers

    from brewery_ai.train.image import PIPELINES

    pipe_cls = getattr(diffusers, PIPELINES["sdxl"])
    dtype = torch.bfloat16 if torch.cuda.is_available() or info.profile.loading.get("bf16_required") else torch.float32
    pipe = pipe_cls.from_pretrained(info.id, torch_dtype=dtype)
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
    pipe.load_lora_weights(str(adapter_dir))
    pipe.fuse_lora(components=["unet"])
    pipe.unload_lora_weights()  # strip the adapter wrappers so the saved UNet holds plain fused weights
    pipe.save_pretrained(out_dir, safe_serialization=True)


def _check_export_space(job: Any, info: Any, out_dir: Path, *, merge: bool, source_dir: Path | None = None) -> None:
    """Refuse an export the disk cannot hold.

    A merged export writes the whole base model (a 32B merge is ~65 GB), and a disk that
    fills up takes the run and the machine with it. The check runs before anything is
    written, so the failure is a sentence instead of a half-finished export.
    """
    from brewery_ai.hardware.disk import check_free_space, model_download_gb

    if job.method == "full" or merge or job.init_from is not None:
        # a full or merged export writes the base weights (plus the merged adapter)
        needed = model_download_gb(getattr(info, "id", ""), getattr(getattr(info, "variant", None), "params_b", None))
        # A full export contains its own weights, so the source is a useful lower bound
        # even when a custom model has no registry parameter count. Staging keeps the
        # old export in place, so do not subtract its size from the available space.
        source_size = _dir_size_gb(source_dir) if source_dir is not None else 0.0
        needed = max(needed, source_size)
        if needed <= 0:
            needed = 1.0  # unknown custom model: use a conservative minimum, not no check
    else:
        # A plain adapter is small, but still check the actual source size (with a
        # small floor) so a full filesystem fails before staging starts.
        source_size = _dir_size_gb(source_dir) if source_dir is not None else 0.0
        needed = max(source_size, 0.01)
    if needed <= 0:
        return
    # The temporary export is a sibling of the destination, so this is the filesystem
    # that will actually receive it (including when the old destination is a mount).
    check_free_space(out_dir.parent, needed, what=f"the export of {getattr(info, 'id', 'the model')}")


def export_run(run_dir: str | Path, out_dir: str | Path, *, merge: bool = False, readme: str | Path | None = None, checkpoint: int | None = None) -> dict[str, Any]:
    """Package a run without destroying a previous export until the new one is complete."""
    run_dir, destination = Path(run_dir), Path(out_dir)
    job = TrainJob.load(run_dir / "job.yaml")
    info = job.resolved_model()
    final = run_dir / "final"
    if checkpoint is not None:
        if job.modality != "image":
            raise ValueError("exporting an earlier checkpoint is supported for image LoRAs")
        final = run_dir / "checkpoints" / f"checkpoint-{int(checkpoint)}"
        if not final.is_dir():
            kept = sorted(p.name.split("-")[-1] for p in (run_dir / "checkpoints").glob("checkpoint-*"))
            raise FileNotFoundError(f"no checkpoint at step {checkpoint}; kept checkpoints: {', '.join(kept) or 'none'}")
    if not final.is_dir():
        raise FileNotFoundError(f"{final} does not exist: the run has not finished")
    _validate_export_destination(run_dir, destination, final)
    readme_path = Path(readme) if readme else None
    if readme_path is not None and not readme_path.is_file():
        raise ValueError(f"README file not found: {readme_path}")
    results_path = run_dir / "results.json"
    try:
        results_data = json.loads(results_path.read_text()) if results_path.exists() else None
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read {results_path}: {exc}") from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    _check_export_space(job, info, destination, merge=merge, source_dir=final)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    out_dir = staging
    kind = "adapter"
    adapter_audit: dict[str, Any] | None = None
    try:
        if job.method in ("lora", "qlora") and job.modality != "image" and (merge or job.init_from is not None or (final / "adapter_config.json").exists()):
            expected_base = job.base_model
            if job.init_from is not None:
                from brewery_ai.train.runner import resolve_start

                expected_base = str(resolve_start(job, run_dir, info) or job.base_model)
            adapter_audit = audit_adapter(final, expected_base=expected_base)
            if adapter_audit["errors"]:
                raise ValueError("adapter audit failed: " + "; ".join(adapter_audit["errors"]))
            (run_dir / "adapter_audit.json").write_text(json.dumps(adapter_audit, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        if job.modality == "image":
            if merge:
                _merge_image(info, final, out_dir)
                kind = "merged"
            else:
                for f in final.iterdir():
                    if f.is_file() and f.name in IMAGE_LORA_FILES:
                        _copy(f, out_dir / f.name)
                kind = "lora"
            samples = run_dir / "samples" if checkpoint is None else run_dir / "samples" / f"step_{int(checkpoint):06d}"
            if samples.is_dir():
                for img in sorted(samples.glob("*.png"))[:8]:
                    _copy(img, out_dir / "samples" / img.name)
        elif job.method == "full":
            for f in final.iterdir():
                if f.is_file() and (f.name in FULL_MODEL_FILES or any(fnmatch(f.name, pattern) for pattern in FULL_MODEL_PATTERNS)):
                    _copy(f, out_dir / f.name)
            kind = "full"
        elif merge or job.init_from is not None:
            # an adapter from a later stage only makes sense on top of the earlier stages, so always merge
            import torch
            from peft import PeftModel
            from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

            from brewery_ai.train import model as tmodel
            from brewery_ai.train.runner import resolve_start

            dtype = torch.bfloat16 if torch.cuda.is_available() or info.profile.loading.get("bf16_required") else torch.float32
            start = resolve_start(job, run_dir, info)
            # embedding runs train the encoder backbone (AutoModel), not a causal LM
            loader = AutoModel if job.modality == "embedding" else AutoModelForCausalLM
            base = loader.from_pretrained(
                start or info.id, dtype=dtype, device_map="auto" if torch.cuda.is_available() else None, token=tmodel.hf_token(), **tmodel.load_extra_kwargs(info)
            )
            merged = PeftModel.from_pretrained(base, final).merge_and_unload()
            merged.save_pretrained(out_dir, max_shard_size="5GB")
            # an embedding run's final/ carries no tokenizer: fall back to the base model's
            tok_src = final if any((final / n).exists() for n in TOKENIZER_FILES) else (start or info.id)
            AutoTokenizer.from_pretrained(tok_src).save_pretrained(out_dir)
            if (final / "generation_config.json").exists():
                _copy(final / "generation_config.json", out_dir / "generation_config.json")
            if job.modality == "embedding" and (final / "embedding_config.json").exists():
                _copy(final / "embedding_config.json", out_dir / "embedding_config.json")
            kind = "merged"
        else:  # plain adapter on the original base model
            for name in (*ADAPTER_FILES, *EMBEDDING_FILES, *TOKENIZER_FILES, "added_tokens.json", "spiece.model", "sentencepiece.bpe.model"):
                if (final / name).exists():
                    _copy(final / name, out_dir / name)

        if job.objective == "rm" and (final / "value_head.pt").exists():
            _copy(final / "value_head.pt", out_dir / "value_head.pt")  # the scalar reward head ships with the adapter

        lic = info.license
        missing_license: list[str] = []
        copied = copy_license_files(info.id, list(lic.copy_files), out_dir, missing=missing_license)
        if missing_license:
            raise ValueError(
                f"could not fetch required licence file(s) for {info.id}: {', '.join(missing_license)}. "
                "The existing export was left unchanged; fetch the files or use a model with a redistributable licence."
            )
        if lic.notice:
            (out_dir / "NOTICE").write_text(lic.notice + "\n", encoding="utf-8")
        if readme_path is not None:
            _copy(readme_path, out_dir / "README.md")
        summary = {
            "brewery_version": job.brewery_version,
            "base_model": job.base_model,
            "method": job.method,
            "objective": job.objective,
            "export": kind,
            "lora": job.lora.model_dump() if job.lora else None,
            "optim": job.optim.model_dump(),
            "max_seq_len": job.data.max_seq_len,
            "results": results_data,
            "checkpoint_step": checkpoint,
            "adapter_audit": adapter_audit,
        }
        (out_dir / "brewery.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
        report = {
            "out_dir": str(destination),
            "kind": kind,
            "files": sorted(p.name for p in out_dir.rglob("*") if p.is_file()),
            "size_gb": _dir_size_gb(out_dir),
            "license_files": copied,
            "license_files_missing": missing_license,
            "adapter_audit": adapter_audit,
        }
        _install_export(staging, destination)
        return report
    finally:
        # A failed build must not destroy the previous export or leave a partial one.
        if staging.exists():
            shutil.rmtree(staging)


def fix_card_repo(folder: str | Path, card_repo: str | None, repo_id: str) -> bool:
    """The model card is written when packaging; point its usage code at the repo it is finally uploaded to."""
    readme = Path(folder) / "README.md"
    if not card_repo or card_repo == repo_id or not readme.is_file():
        return False
    text = readme.read_text(encoding="utf-8")
    fixed = text.replace(f'"{card_repo}"', f'"{repo_id}"').replace(f"huggingface.co/{card_repo})", f"huggingface.co/{repo_id})")
    if fixed != text:
        readme.write_text(fixed, encoding="utf-8")
    return fixed != text


class _ExistingPublicRepoError(RuntimeError):
    """An intentional refusal, rather than a Hub transport/authentication error."""


def _hub_error(exc: Exception, repo_id: str) -> RuntimeError:
    """Turn a Hub error into something the user can act on.

    A read-only token used to escape as a raw ``huggingface_hub`` traceback; the user
    only learns that their token cannot write by reading a stack trace.
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return RuntimeError(
            f"the Hugging Face token was refused ({status}) for {repo_id}. It needs write access: "
            "create a token with the 'write' role at https://huggingface.co/settings/tokens and log in again "
            "(hf auth login, or set HF_TOKEN)."
        )
    if status == 404:
        return RuntimeError(f"{repo_id} was not found on the Hub, or the token cannot see it.")
    return RuntimeError(f"the upload to {repo_id} failed: {exc}")


def push_folder(
    folder: str | Path,
    repo_id: str,
    *,
    private: bool = True,
    commit_message: str | None = None,
    token: str | None = None,
    card_repo: str | None = None,
    return_info: bool = False,
) -> str | dict[str, Any]:
    from huggingface_hub import HfApi

    fix_card_repo(folder, card_repo, repo_id)

    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    try:
        # Always create new repositories private. A requested public upload must not
        # expose an empty repository before its contents are ready.
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        was_private = bool(getattr(info, "private", True))
        if private and not was_private:
            raise _ExistingPublicRepoError(f"{repo_id} already exists and is PUBLIC, so nothing was uploaded. Choose another name, or upload it publicly on purpose.")
        commit = api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(folder),
            commit_message=commit_message or "Upload model brewed with Brewery",
        )
        revision = getattr(commit, "oid", None) or getattr(commit, "commit_id", None)
        if not private and was_private:
            # Do not expose existing files until the new upload has completed. If the
            # visibility change fails, make a best effort to leave the repo private.
            try:
                api.update_repo_settings(repo_id=repo_id, repo_type="model", private=False)
            except Exception:
                try:
                    api.update_repo_settings(repo_id=repo_id, repo_type="model", private=True)
                except Exception:
                    log.warning("could not restore private visibility for %s after a failed public switch", repo_id)
                raise
            print(f"{repo_id} was private; it is now public, so everything in it is readable by everyone.", file=sys.stderr)
    except _ExistingPublicRepoError:
        raise
    except Exception as exc:  # noqa: BLE001 - a failed upload must read as a message, not a traceback
        raise _hub_error(exc, repo_id) from exc
    url = f"https://huggingface.co/{repo_id}"
    if return_info:
        return {"url": url, "repo_id": repo_id, "revision": revision}
    return url


GGUF_QUANTS = ("F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")



def _which_any(*names: str) -> str | None:
    "shutil.which over each name and (on Windows) its .exe variant."
    for name in names:
        found = shutil.which(name)
        if found:
            return found
        if os.name == "nt" and not name.lower().endswith(".exe"):
            found = shutil.which(name + ".exe")
            if found:
                return found
    return None


def _llama_cpp_candidates(llama_cpp_dir: str | Path | None = None) -> list[Path]:
    """Where to look for a llama.cpp checkout: the explicit dir, $LLAMA_CPP, then common places."""
    out: list[Path] = []
    if llama_cpp_dir:
        out.append(Path(llama_cpp_dir).expanduser())
    env = os.environ.get("LLAMA_CPP")
    if env:
        out.append(Path(env).expanduser())
    home = Path.home()
    out += [
        home / "llama.cpp",
        home / "src" / "llama.cpp",
        home / "code" / "llama.cpp",
        home / "projects" / "llama.cpp",
        home / ".brewery" / "llama.cpp",
        Path.cwd() / "llama.cpp",
        Path("C:/llama.cpp"),
    ]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        out += [Path(local) / "Programs" / "llama.cpp", Path(local) / "llama.cpp"]
    for var in ("ProgramFiles", "ProgramFiles(x86)"):
        base = os.environ.get(var)
        if base:
            out.append(Path(base) / "llama.cpp")
    out.append(home / "AppData" / "Local" / "Programs" / "llama.cpp")
    return out


def _quantize_candidates(root: Path) -> list[Path]:
    """Where a built llama-quantize can live inside a llama.cpp checkout: Linux/macOS builds put it in
    ``build/bin/llama-quantize``, Windows builds in ``build/bin/Release/llama-quantize.exe``."""
    names = ("llama-quantize.exe", "llama-quantize") if os.name == "nt" else ("llama-quantize", "llama-quantize.exe")
    dirs = [
        root / "build" / "bin" / "Release",
        root / "build" / "bin" / "Debug",
        root / "build" / "bin",
        root / "build" / "Release",
        root / "build",
        root,
    ]
    # a checkout built into a named build directory (build-dgx, build-cuda, ...) is just as common
    for pattern in ("build*/bin/Release", "build*/bin/Debug", "build*/bin", "build*/Release", "build*"):
        for extra in sorted(root.glob(pattern)):
            if extra.is_dir() and extra not in dirs:
                dirs.append(extra)
    return [d / n for d in dirs for n in names]


def _find_llama_cpp(llama_cpp_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Locate llama.cpp's ``convert_hf_to_gguf.py`` and ``llama-quantize``.

    Search order: an explicit ``llama_cpp_dir``, ``$LLAMA_CPP``, common checkout locations
    (``~/llama.cpp``, ``~/src/llama.cpp``, ``./llama.cpp``, ...), then ``convert_hf_to_gguf.py``
    or ``llama-quantize`` on PATH. Raises ``FileNotFoundError`` with install hints.
    """
    for d in _llama_cpp_candidates(llama_cpp_dir):
        conv = d / "convert_hf_to_gguf.py"
        if conv.exists():
            candidates = _quantize_candidates(d)
            quant = next((q for q in candidates if q.exists()), d / "llama-quantize")
            return conv, quant
    on_path = _which_any("convert_hf_to_gguf.py")
    if on_path:
        conv = Path(on_path)
        quant_path: str | Path | None = _which_any("llama-quantize")
        if not quant_path:
            existing = next((q for q in _quantize_candidates(conv.parent) if q.exists()), None)
            quant_path = str(existing) if existing else str(conv.parent / "llama-quantize")
        return conv, Path(quant_path)
    quant_on_path = _which_any("llama-quantize")
    if quant_on_path:
        conv = Path(quant_on_path).parent / "convert_hf_to_gguf.py"
        if conv.exists():
            return conv, Path(quant_on_path)
    hint = [
        "llama.cpp not found for GGUF export. Point --llama-cpp-dir or $LLAMA_CPP at a llama.cpp checkout",
        "(with convert_hf_to_gguf.py + a built llama-quantize), put them on PATH, or clone one:",
        "  git clone https://github.com/ggml-org/llama.cpp",
        "  cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build --target llama-quantize -j",
        "  set LLAMA_CPP=(path to llama.cpp)   (Windows: setx LLAMA_CPP C:\\path\\to\\llama.cpp)",
    ]
    raise FileNotFoundError(chr(10).join(hint))


def llama_cpp_status(llama_cpp_dir: str | Path | None = None) -> dict[str, Any]:
    """Preflight for GGUF export: is a llama.cpp checkout usable, and where is it?"""
    try:
        convert_py, quantize_bin = _find_llama_cpp(llama_cpp_dir)
    except FileNotFoundError as exc:
        return {"found": False, "error": str(exc)}
    return {"found": True, "dir": str(convert_py.parent), "convert": str(convert_py), "quantize": str(quantize_bin), "quantize_built": quantize_bin.exists()}


def export_gguf(run_dir: str | Path, out_path: str | Path, *, quant: str = "Q4_K_M", llama_cpp_dir: str | Path | None = None, smoke_test: bool = True) -> dict[str, Any]:
    """Convert a finished TEXT run to GGUF for llama.cpp / Ollama.

    Merges any adapter into the base first (GGUF needs full weights, via :func:`export_run`),
    runs llama.cpp's ``convert_hf_to_gguf.py`` to an f16 GGUF, then ``llama-quantize`` to the
    chosen level, and smoke-tests the result. Requires a local llama.cpp build; the conversion
    runs on the machine that has it (CI/hardware), while the guards + tooling discovery are
    unit-tested here.
    """
    import subprocess
    import sys

    run_dir, out_path = Path(run_dir), Path(out_path)
    job = TrainJob.load(run_dir / "job.yaml")
    if job.modality != "text":
        raise ValueError("GGUF export is for text models; image LoRAs export as adapter folders")
    if quant not in GGUF_QUANTS:
        raise ValueError(f"unknown quantization {quant!r}; one of: {', '.join(GGUF_QUANTS)}")
    convert_py, quantize_bin = _find_llama_cpp(llama_cpp_dir)

    merged_dir = run_dir / "gguf_merge"
    export_run(run_dir, merged_dir, merge=True)  # full HF weights to convert

    out_path.parent.mkdir(parents=True, exist_ok=True)
    f16 = out_path.with_suffix(".f16.gguf")
    # convert_hf_to_gguf.py imports the gguf package from the llama.cpp checkout itself; make that
    # importable so a stale pip gguf cannot break the conversion.
    conv_env = dict(os.environ)
    gguf_py = convert_py.parent / "gguf-py"
    if gguf_py.is_dir():
        conv_env["PYTHONPATH"] = str(gguf_py) + (os.pathsep + conv_env["PYTHONPATH"] if conv_env.get("PYTHONPATH") else "")
    conv = subprocess.run([sys.executable, str(convert_py), str(merged_dir), "--outtype", "f16", "--outfile", str(f16)], env=conv_env, capture_output=True, text=True, errors="replace")
    if conv.returncode != 0:
        import shutil
        # an architecture llama.cpp has no converter for (QuarkForCausalLM, ...) ends here: say so
        # plainly and do not leave the merged HF copy (hundreds of MB) behind for a conversion
        # that cannot succeed
        shutil.rmtree(merged_dir, ignore_errors=True)
        f16.unlink(missing_ok=True)
        out_lines = [ln.strip() for ln in ((conv.stderr or "") + "\n" + (conv.stdout or "")).splitlines() if ln.strip()]
        detail = next((ln for ln in out_lines if "not supported" in ln.lower()), out_lines[-1] if out_lines else f"exit code {conv.returncode}")
        raise RuntimeError(f"llama.cpp cannot convert {job.base_model} to GGUF: {detail}")
    if quant == "F16":
        f16.replace(out_path)
    else:
        if not quantize_bin.exists():
            raise FileNotFoundError(f"llama-quantize not found at {quantize_bin}; build llama.cpp first")
        subprocess.run([str(quantize_bin), str(f16), str(out_path), quant], check=True)
        f16.unlink(missing_ok=True)

    meta = None
    if smoke_test:
        try:
            from gguf import GGUFReader

            meta = {"tensors": len(GGUFReader(str(out_path)).tensors)}
        except Exception:
            meta = None  # the gguf library is optional; the file exists either way
    return {"gguf": str(out_path), "quant": quant, "size_gb": round(out_path.stat().st_size / 1024**3, 3), "base_model": job.base_model, "smoke": meta}
