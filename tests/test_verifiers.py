"""Tests for the RL reward verifiers (verifiers.py)."""

from __future__ import annotations

import pytest

from brewery_ai import verifiers as V


def test_exact_match_string():
    v = V.ExactMatchVerifier(expected="Paris")
    assert v.verify("capital of france?", "Paris") == 1.0
    assert v.verify("capital of france?", "paris") == 1.0  # case-insensitive by default
    assert v.verify("capital of france?", "Lyon") == 0.0
    assert V.ExactMatchVerifier(expected="Paris", case_sensitive=True).verify("p", "paris") == 0.0
    # fences are stripped before comparing
    assert V.ExactMatchVerifier(expected="42").verify("q", "```\n42\n```") == 1.0


def test_exact_match_numeric_and_empty():
    v = V.ExactMatchVerifier(expected="42", numeric=True)
    assert v.verify("q", "The answer is 42.") == 1.0
    assert v.verify("q", "The answer is 43.") == 0.0
    assert V.ExactMatchVerifier(expected="").verify("q", "anything") == 0.0  # no reference never matches


def test_format_verifier_regex_and_json():
    rv = V.FormatVerifier(regex=r"\d+\s+\w+")
    assert rv.verify("q", "12 apples") == 1.0
    assert rv.verify("q", "no digits here") == 0.0
    assert V.FormatVerifier(regex="(").verify("q", "x") == 0.0  # bad regex, no crash

    jv = V.FormatVerifier(json_type="object")
    assert jv.verify("q", '{"a": 1}') == 1.0
    assert jv.verify("q", '```json\n{"a": 1}\n```') == 1.0  # fences stripped
    assert jv.verify("q", "[1, 2]") == 0.0  # wrong shape
    assert jv.verify("q", "not json") == 0.0
    assert V.FormatVerifier(json_type="array").verify("q", "[1, 2]") == 1.0

    assert V.FormatVerifier().verify("q", "x") == 0.0  # nothing declared


def test_code_execution_verifier():
    v = V.CodeExecutionVerifier(tests=[{"stdin": "", "expected": "4"}], timeout=10.0)
    assert v.verify("q", "print(2 + 2)") == 1.0
    assert v.verify("q", "print(5)") == 0.0
    assert v.verify("q", "raise ValueError('boom')") == 0.0
    assert v.verify("q", "") == 0.0  # empty program
    assert V.CodeExecutionVerifier(tests=[]).verify("q", "print(1)") == 0.0  # no tests


def test_code_execution_partial_credit():
    prog = "import sys; print(int(sys.stdin.read().strip()) * 2)"
    tests = [{"stdin": "2", "expected": "4"}, {"stdin": "3", "expected": "6"}, {"stdin": "4", "expected": "999"}]
    v = V.CodeExecutionVerifier(tests=tests, timeout=10.0)
    assert v.verify("q", prog) == pytest.approx(2 / 3)


def test_code_execution_timeout_is_zero_not_hang():
    v = V.CodeExecutionVerifier(tests=[{"stdin": "", "expected": "x"}], timeout=0.3)
    assert v.verify("q", "import time; time.sleep(5); print('x')") == 0.0


def test_callable_verifier():
    v = V.CallableVerifier(path="unused")
    v._fn = lambda prompt, completion: 0.5 if completion else 0.0
    assert v.verify("q", "x") == 0.5
    assert v.verify("q", "") == 0.0
    v2 = V.CallableVerifier(path="unused")
    v2._fn = lambda p, c: 1 / 0  # a raising scorer scores 0.0, never crashes the run
    assert v2.verify("q", "x") == 0.0


def test_verifier_from_spec():
    assert isinstance(V.verifier_from_spec({"type": "exact", "expected": "x"}), V.ExactMatchVerifier)
    assert isinstance(V.verifier_from_spec({"type": "format", "regex": "x"}), V.FormatVerifier)
    assert isinstance(V.verifier_from_spec({"type": "code", "tests": []}), V.CodeExecutionVerifier)
    assert isinstance(V.verifier_from_spec({"type": "callable", "path": "a.b"}), V.CallableVerifier)
    assert V.verifier_from_spec(None) is None
    assert V.verifier_from_spec({}) is None
    with pytest.raises(ValueError):
        V.verifier_from_spec({"type": "bogus"})
    with pytest.raises(ValueError):
        V.verifier_from_spec({"expected": "x"})  # no type


def test_trainjob_verifier_field_roundtrip_and_validation(tmp_path):
    """P3.4: a verifier can be declared in job YAML (TrainJob.verifier) and is validated."""
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import TrainJob, build_job, validate_job

    m = get_model("Qwen/Qwen3-8B")
    job, report = build_job(model=m, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0)
    assert not report["errors"]
    assert "verifier" in TrainJob.model_fields

    job.verifier = {"type": "exact", "expected": "42", "numeric": True}
    path = job.save(tmp_path / "job.yaml")
    assert TrainJob.load(path).verifier == {"type": "exact", "expected": "42", "numeric": True}
    errors, _ = validate_job(job, m)
    assert not any("verifier" in e for e in errors)

    job.verifier = {"type": "bogus"}  # unknown verifier type is rejected
    errors, _ = validate_job(job, m)
    assert any("verifier" in e for e in errors)

    job.verifier = None  # absent is fine
    errors, _ = validate_job(job, m)
    assert not any("verifier" in e for e in errors)


def _fake_resource(calls):
    import types

    fake = types.ModuleType("resource")
    fake.RLIMIT_CPU, fake.RLIMIT_FSIZE, fake.RLIMIT_NOFILE, fake.RLIMIT_AS = 0, 1, 2, 3
    fake.setrlimit = lambda res, val: calls.append((res, val))
    return fake


def test_code_execution_rlimits_set_on_posix(monkeypatch):
    import sys

    from brewery_ai import verifiers as V

    calls: list = []
    monkeypatch.setitem(sys.modules, "resource", _fake_resource(calls))
    monkeypatch.setattr(sys, "platform", "linux")
    v = V.CodeExecutionVerifier(tests=[{"stdin": "", "expected": "x"}], timeout=2.0, max_memory_mb=256)
    v._preexec()
    by_res = dict(calls)
    assert by_res[0] == (3, 3)  # RLIMIT_CPU = int(timeout)+1, as (soft, hard)
    assert by_res[1] == (32 * 1024 * 1024,) * 2  # RLIMIT_FSIZE from max_output_mb
    assert by_res[2] == (256, 256)  # RLIMIT_NOFILE
    assert by_res[3] == (512 * 1024 * 1024,) * 2  # RLIMIT_AS is 2x the RSS cap: VA, not RSS


def test_code_execution_memory_cap_is_on_by_default(monkeypatch):
    import sys

    from brewery_ai import verifiers as V

    calls: list = []
    monkeypatch.setitem(sys.modules, "resource", _fake_resource(calls))
    monkeypatch.setattr(sys, "platform", "linux")
    V.CodeExecutionVerifier(tests=[{"stdin": "", "expected": "x"}])._preexec()
    assert 3 in {res for res, _ in calls}  # a default cap exists, so RLIMIT_AS is set


def test_code_execution_memory_cap_can_be_disabled(monkeypatch):
    import sys

    from brewery_ai import verifiers as V

    calls: list = []
    monkeypatch.setitem(sys.modules, "resource", _fake_resource(calls))
    monkeypatch.setattr(sys, "platform", "linux")
    V.CodeExecutionVerifier(tests=[{"stdin": "", "expected": "x"}], max_memory_mb=None)._preexec()
    assert 3 not in {res for res, _ in calls}  # RLIMIT_AS absent when the cap is disabled


def test_code_execution_preexec_is_noop_on_windows(monkeypatch):
    import sys

    from brewery_ai import verifiers as V

    monkeypatch.setattr(sys, "platform", "win32")
    v = V.CodeExecutionVerifier(tests=[{"stdin": "", "expected": "4"}])
    v._preexec()  # must not raise or import resource on Windows
    assert v.verify("q", "print(2 + 2)") == 1.0  # scoring still works; rlimits are a no-op here

def test_code_execution_output_cap_keeps_scoring():
    """A program that floods stdout is truncated, not buffered without limit."""
    prog = "print('42'); print('x' * 5_000_000)"
    v = V.CodeExecutionVerifier(tests=[{"stdin": "", "expected": "42"}], timeout=30.0, max_stdout_mb=1)
    assert v.verify("q", prog) == 1.0


def test_code_execution_memory_watchdog_kills_runaway():
    """max_memory_mb kills a hogging child instead of letting it eat the machine."""
    prog = "x = bytearray(400 * 1024 * 1024); import time; time.sleep(5); print('done')"
    v = V.CodeExecutionVerifier(tests=[{"stdin": "", "expected": "done"}], timeout=30.0, max_memory_mb=50)
    assert v.verify("q", prog) == 0.0


def test_outputs_match_strict_numbers():
    assert V._outputs_match("not 42", "42") == 1.0  # loose: contains the number
    assert V._outputs_match("not 42", "42", strict=True) == 0.0  # strict: must BE the number
    assert V._outputs_match("42.0", "42", strict=True) == 1.0  # formatting still tolerated
    assert V._outputs_match(" 42 ", "42", strict=True) == 1.0


def test_code_execution_max_tests_cap():
    """Only max_tests tests are scored, so a huge suite cannot stall the RL loop."""
    tests = [{"stdin": "", "expected": "4"}] * 2 + [{"stdin": "", "expected": "999"}] * 20
    v = V.CodeExecutionVerifier(tests=tests, timeout=10.0, max_tests=2)
    assert v.verify("q", "print(4)") == 1.0
