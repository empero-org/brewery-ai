"""Checks that exist must be able to fail: eval gating, verifier caps and verifier errors."""

import pytest

from brewery_ai.train.eval import apply_gate, evaluate_completion
from brewery_ai.verifiers import CallableVerifier, CodeExecutionVerifier

# -- eval gating ----------------------------------------------------------------


def test_item_with_no_gating_check_still_gates_on_content():
    checks, passed = evaluate_completion("something", {"allow_truncated": True}, truncated=True)
    assert checks == {"non_empty": True} and passed is True


def test_item_with_no_gating_check_fails_on_a_blank_completion():
    checks, passed = evaluate_completion("   \n ", {"allow_truncated": True}, truncated=True)
    assert checks == {"non_empty": False} and passed is False


def test_declared_checks_still_win_over_the_fallback():
    checks, passed = evaluate_completion("hello", {"contains": "bye"}, truncated=False)
    assert "non_empty" not in checks
    assert passed is False


def test_baseline_without_pass_rate_fails_loudly():
    ok, reasons = apply_gate(0.10, 0.0, {"job_id": "x"}, 0.0)
    assert ok is False
    assert any("no pass_rate" in r for r in reasons)


def test_baseline_with_pass_rate_still_compares():
    ok, reasons = apply_gate(0.10, 0.0, {"pass_rate": 0.50}, 0.0)
    assert ok is False and any("regression" in r for r in reasons)
    ok, _ = apply_gate(0.55, 0.0, {"pass_rate": 0.50}, 0.0)
    assert ok is True


def test_zero_baseline_is_not_treated_as_missing():
    ok, reasons = apply_gate(0.10, 0.0, {"pass_rate": 0.0}, 0.0)
    assert ok is True and reasons == []


# -- verifier resource caps -----------------------------------------------------


def test_memory_cap_is_on_by_default_and_scales_with_ram():
    cap = CodeExecutionVerifier().max_memory_mb
    assert isinstance(cap, int)
    assert 2048 <= cap <= 8192


def test_memory_cap_tracks_system_ram(monkeypatch):
    import psutil

    class _VM:
        def __init__(self, total):
            self.total = total

    # 64 GB machine -> a quarter, clamped to the ceiling
    monkeypatch.setattr(psutil, "virtual_memory", lambda: _VM(64 * 1024**3))
    assert CodeExecutionVerifier().max_memory_mb == 8192
    # 4 GB machine -> a quarter, clamped to the floor
    monkeypatch.setattr(psutil, "virtual_memory", lambda: _VM(4 * 1024**3))
    assert CodeExecutionVerifier().max_memory_mb == 2048


def test_memory_cap_falls_back_when_psutil_is_missing(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "psutil":
            raise ImportError("gone")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert CodeExecutionVerifier().max_memory_mb == 2048


def test_memory_cap_can_be_disabled():
    assert CodeExecutionVerifier(max_memory_mb=None).max_memory_mb is None


def test_explicit_memory_cap_wins():
    assert CodeExecutionVerifier(max_memory_mb=512).max_memory_mb == 512


def test_generated_code_writes_into_a_scratch_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    v = CodeExecutionVerifier(tests=[{"stdin": "", "expected": "ok"}])
    assert v.verify("", "open('probe.txt','w').write('x')\nprint('ok')") == 1.0
    assert not (tmp_path / "probe.txt").exists()


def test_runaway_memory_is_killed():
    v = CodeExecutionVerifier(tests=[{"stdin": "", "expected": "done"}], timeout=20, max_memory_mb=256)
    code = "x = []\nwhile True:\n    x.append(bytearray(1024 * 1024))\n"
    assert v.verify("", code) == 0.0  # killed, so no "done"


# -- callable verifier ----------------------------------------------------------


def test_broken_callable_path_stops_the_run():
    """A verifier that cannot be loaded is a configuration error, not a failing model.

    Scoring 0.0 made every reward 0.0, every group constant, and GRPO's advantage
    identically zero - so the run reported "completed" without learning anything.
    """
    from brewery_ai.verifiers import VerifierError

    v = CallableVerifier(path="brewery_ai.verifiers:definitely_not_here")
    with pytest.raises(VerifierError, match="definitely_not_here"):
        v.verify("p", "c")


def test_callable_without_a_module_stops_the_run():
    from brewery_ai.verifiers import VerifierError

    v = CallableVerifier(path="justaname")
    with pytest.raises(VerifierError, match="dotted or colon path"):
        v.verify("p", "c")


def test_a_callable_that_raises_scores_zero_once_then_stops():
    # _strip_fences takes one argument, so calling it with two raises TypeError
    from brewery_ai.verifiers import VerifierError

    v = CallableVerifier(path="brewery_ai.verifiers:_strip_fences")
    assert v.verify("p", "c") == 0.0  # one bad sample must not kill the run
    assert v.verify("p", "c") == 0.0
    with pytest.raises(VerifierError, match="meaningless"):
        v.verify("p", "c")  # every sample failed: the verifier is broken


def test_working_callable_is_used():
    # _outputs_match(got, expected) returns a float-compatible bool
    v = CallableVerifier(path="brewery_ai.verifiers:_outputs_match")
    assert v.verify("same", "same") == 1.0
    assert v.verify("different", "same") == 0.0


# -- kernel probe isolation -----------------------------------------------------


def test_caller_facts_are_not_mixed_with_live_probe():
    from brewery_ai.hardware.kernels import kernel_warnings

    # capability given, arch list given: no probe should override either
    out = kernel_warnings(capability="12.0", arch_list=["sm_120"], torch_version="2.11.0", triton_version="3.9.0", fla_installed=False)
    assert out == []


def test_generic_sizes_an_unknown_card_from_vram():
    from brewery_ai.hardware import gpus

    # small parts are consumer and slow; big parts are datacenter and fast
    assert gpus.generic(6).consumer is True
    assert gpus.generic(80).consumer is False
    assert gpus.generic(6).tflops < gpus.generic(24).tflops < gpus.generic(80).tflops


def test_generic_tflops_is_monotonic_in_vram():
    from brewery_ai.hardware import gpus

    sizes = [2, 6, 8, 12, 16, 24, 40, 80, 141]
    values = [gpus.generic(v).tflops for v in sizes]
    assert values == sorted(values)


def test_generic_overrides_still_win():
    from brewery_ai.hardware import gpus

    assert gpus.generic(80, consumer=True).consumer is True
    assert gpus.generic(6, consumer=False).consumer is False
    assert gpus.generic(6, tflops=999).tflops == 999


def test_generic_fp32_is_slower_than_bf16():
    from brewery_ai.hardware import gpus

    assert gpus.generic(24, bf16=False).tflops < gpus.generic(24, bf16=True).tflops