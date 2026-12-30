"""P7.1: estimator coverage for the planned RL/preference objectives.

The estimator is back-of-the-envelope by design; these are property tests (relative
sanity + the shipped sft/cpt/dpo behaviour preserved), not exact-GB assertions.
"""

from __future__ import annotations

import pytest

from brewery_ai.hardware.estimate import TrainShape, estimate_hours, estimate_memory
from brewery_ai.hardware.gpus import CATALOG
from brewery_ai.models.registry import get_model


def _model():
    return get_model("Qwen/Qwen3-8B")


def _shape(obj, **kw):
    base = {"method": "lora", "objective": obj, "seq_len": 1024, "micro_batch": 1}
    base.update(kw)
    return TrainShape(**base)


def test_pair_objectives_share_the_dpo_activation_peak():
    m = _model()
    sft = estimate_memory(m, _shape("sft"))
    dpo = estimate_memory(m, _shape("dpo"))
    orpo = estimate_memory(m, _shape("orpo"))
    rm = estimate_memory(m, _shape("rm"))
    assert dpo.total_gb > sft.total_gb  # a pair peaks above a single sequence
    assert orpo.total_gb == pytest.approx(dpo.total_gb)  # ORPO/RM run the same pair peak ...
    assert rm.total_gb == pytest.approx(dpo.total_gb)  # ... (the reference pass is flops, not memory)


def test_single_sequence_objectives_match_sft_memory():
    m = _model()
    sft = estimate_memory(m, _shape("sft"))
    for obj in ("kto", "embedding", "distill"):
        assert estimate_memory(m, _shape(obj)).total_gb == pytest.approx(sft.total_gb), obj


def test_grpo_memory_scales_with_rollouts():
    m = _model()
    sft = estimate_memory(m, _shape("sft"))
    g2 = estimate_memory(m, _shape("grpo", rollouts=2))
    g4 = estimate_memory(m, _shape("grpo", rollouts=4))
    assert g4.total_gb > g2.total_gb > sft.total_gb


def test_new_objectives_carry_notes_and_dpo_does_not():
    m = _model()
    for obj in ("orpo", "rm", "kto", "grpo"):
        assert estimate_memory(m, _shape(obj)).notes, f"{obj} should carry an explanatory note"
    # the shipped dpo path keeps its existing (note-free) behaviour - a regression guard
    assert estimate_memory(m, _shape("dpo")).notes == []


def test_hours_dpo_adds_the_reference_pass_over_orpo():
    m = _model()
    gpu = CATALOG[0]
    h_sft = estimate_hours(m, _shape("sft"), 1e6, gpu)[0]
    h_orpo = estimate_hours(m, _shape("orpo"), 1e6, gpu)[0]
    h_dpo = estimate_hours(m, _shape("dpo"), 1e6, gpu)[0]
    assert h_dpo > h_orpo > h_sft  # orpo doubles pair flops; dpo doubles + the reference pre-pass


def test_grpo_hours_scale_with_rollouts():
    m = _model()
    gpu = CATALOG[0]
    h2 = estimate_hours(m, _shape("grpo", rollouts=2), 1e6, gpu)[0]
    h4 = estimate_hours(m, _shape("grpo", rollouts=4), 1e6, gpu)[0]
    assert h4 > h2


def test_fits_unified_is_more_conservative_than_fits():
    from brewery_ai.hardware.estimate import HEADROOM, UNIFIED_HEADROOM, MemoryEstimate

    assert UNIFIED_HEADROOM < HEADROOM
    est = MemoryEstimate(total_gb=10.0, breakdown={}, trainable_params=0, notes=[])
    assert est.fits(12.0) and not est.fits(10.5)  # 12*0.92=11.04 >= 10 > 10.5*0.92=9.66
    assert est.fits_unified(20.0) and not est.fits_unified(14.0)  # 20*0.70=14 >= 10 > 14*0.70=9.8


def test_apple_silicon_note_mentions_unified_and_fits_unified():
    from brewery_ai.hardware.estimate import apple_silicon_note

    note = apple_silicon_note(16.0)
    assert "16" in note and "unified" in note.lower() and "fits_unified" in note