"""The image trainer's RNG state must round-trip without unpickling untrusted data.

Checkpoints save the trainer RNG into ``trainer_state.json``. The state is now
serialized as plain JSON; older checkpoints stored it as base64 pickle, and
resume still accepts those - but decodes them with a restricted unpickler so a
tampered checkpoint cannot execute code.
"""

from __future__ import annotations

import base64
import pickle
import random

import pytest

from brewery_ai.train.image import (
    _legacy_rng_state_from_base64,
    _rng_state_from_json,
    _rng_state_to_json,
)


def test_image_rng_state_roundtrips_through_json():
    rng = random.Random(1234)
    for _ in range(50):
        rng.random()
    rng.gauss(0, 1)  # exercises a non-None gauss_next
    state = rng.getstate()
    assert _rng_state_from_json(_rng_state_to_json(state)) == state


def test_image_rng_state_json_is_plain_data():
    saved = _rng_state_to_json(random.Random(7).getstate())
    assert saved["python_version"] == 3
    internalstate, gauss = saved["python"]
    assert isinstance(internalstate, list)
    assert all(isinstance(value, int) for value in internalstate)
    assert gauss is None or isinstance(gauss, float)


def test_legacy_base64_pickle_state_still_resumes():
    rng = random.Random(99)
    for _ in range(10):
        rng.random()
    blob = base64.b64encode(pickle.dumps(rng.getstate())).decode("ascii")
    assert _legacy_rng_state_from_base64(blob) == rng.getstate()


def test_legacy_loader_refuses_code_execution():
    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    blob = base64.b64encode(pickle.dumps(Evil())).decode("ascii")
    with pytest.raises(pickle.UnpicklingError):
        _legacy_rng_state_from_base64(blob)


def test_malformed_legacy_blob_raises_cleanly():
    blob = base64.b64encode(b"not a pickle").decode("ascii")
    with pytest.raises(pickle.UnpicklingError):
        _legacy_rng_state_from_base64(blob)
