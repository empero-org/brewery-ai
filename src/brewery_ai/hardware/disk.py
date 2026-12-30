"""Free-space checks before writing something big.

A merged 32B export is ~65 GB and a model download is tens of gigabytes. Filling the
disk takes the whole box down (and takes the run with it), so the size is checked
*before* the write, not after it fails.

The check is deliberately conservative: it asks for the size that is about to be
written plus a margin, and refuses only when the filesystem cannot hold it. It never
guesses how big a model is - the caller passes the number it already knows.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

GB = 1024**3

#: Extra room kept free so a nearly-full disk does not fail on the last file.
MARGIN_GB = 2.0


class InsufficientSpace(RuntimeError):
    """There is not enough room on disk for what was about to be written."""


def free_gb(path: str | Path = ".") -> float:
    """Free space on the filesystem that ``path`` lives on, in GB."""
    check = Path(os.path.abspath(os.path.expanduser(str(path))))
    while not check.exists() and check.parent != check:
        check = check.parent  # the target folder may not exist yet
    return shutil.disk_usage(check).free / GB


def check_free_space(path: str | Path, needed_gb: float, *, what: str = "the download", margin_gb: float = MARGIN_GB) -> float:
    """Raise :class:`InsufficientSpace` unless ``needed_gb`` fits on ``path``'s filesystem.

    Returns the free space in GB, so a caller can report it.
    """
    free = free_gb(path)
    if needed_gb <= 0:
        return free
    if free < needed_gb + margin_gb:
        raise InsufficientSpace(
            f"{what} needs {needed_gb:.1f} GB but only {free:.1f} GB is free on "
            f"{Path(os.path.abspath(os.path.expanduser(str(path))))}. Free some space (or point the "
            f"cache elsewhere) and try again."
        )
    return free


def model_download_gb(model_id: str, params_b: float | None = None) -> float:
    """Rough download size of a model's weights, in GB.

    Only used as a lower bound for the space check: a 4-bit quantisation is smaller
    than the bf16 weights, so the estimate deliberately rounds up.
    """
    if params_b and params_b > 0:
        return params_b * 2.0 + 1.0  # bf16 weights plus the tokenizer and configs
    return 0.0  # unknown: no check (an unknown size must not block a download)
