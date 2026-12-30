"""Tests for the eval harness (train/eval.py): suite loading, metrics, gating, and a
tiny end-to-end run that loads a real (random-weight) model on CPU."""

from __future__ import annotations

import json

import pytest
import yaml

from brewery_ai.train import eval as E

# -- pure helpers -----------------------------------------------------------


def test_repetition_rate():
    assert E.repetition_rate("the cat the cat the cat sat") == pytest.approx(0.25)
    assert E.repetition_rate("completely unique words here now") == 0.0
    assert E.repetition_rate("short") == 0.0  # fewer words than the n-gram size


def test_word_count_and_fences():
    assert E.word_count("a b  c") == 3
    assert E.strip_fences("```json\n{\"a\": 1}\n```") == '{"a": 1}'
    assert E.parse_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert E.parse_json("not json") is None


def test_evaluate_completion_branches():
    checks, passed = E.evaluate_completion('{"a": 1}', {"format": "json", "min_words": 1}, False)
    assert passed and checks["format_json"] and checks["min_words"] and checks["not_truncated"]

    _, passed = E.evaluate_completion("plain text", {"format": "json"}, False)
    assert not passed

    _, passed = E.evaluate_completion("the flour rises", {"contains": "flour"}, False)
    assert passed

    _, passed = E.evaluate_completion("abc 123", {"regex": r"\d+"}, False)
    assert passed

    # a bad regex fails loudly instead of raising
    _, passed = E.evaluate_completion("abc", {"regex": "("}, False)
    assert not passed

    # truncation gates unless explicitly allowed
    _, passed = E.evaluate_completion("hi", {}, True)
    assert not passed
    _, passed = E.evaluate_completion("hi", {"allow_truncated": True}, True)
    assert passed

    # an unknown format value fails rather than silently passing
    _, passed = E.evaluate_completion("x", {"format": "xml"}, False)
    assert not passed

    # a bare item with nothing declared and not truncated passes
    _, passed = E.evaluate_completion("hello world", None, False)
    assert passed


def test_apply_gate():
    ok, reasons = E.apply_gate(0.9, 0.8, None, 0.0)
    assert ok and not reasons

    ok, reasons = E.apply_gate(0.5, 0.8, None, 0.0)
    assert not ok and any("threshold" in r for r in reasons)

    # regression below baseline
    ok, _ = E.apply_gate(0.7, 0.0, {"pass_rate": 0.9}, 0.0)
    assert not ok

    # within tolerance
    ok, _ = E.apply_gate(0.85, 0.0, {"pass_rate": 0.9}, 0.1)
    assert ok


def test_gate_passed_helper(tmp_path):
    from brewery_ai.train.eval import gate_passed

    # not evaluated yet -> False with a reason (never mistaken for a pass)
    gate, reasons = gate_passed(tmp_path)
    assert gate is False and reasons

    (tmp_path / "eval_summary.json").write_text(json.dumps({"gate": True, "gate_reasons": []}))
    assert gate_passed(tmp_path) == (True, [])

    (tmp_path / "eval_summary.json").write_text(json.dumps({"gate": False, "gate_reasons": ["pass_rate 0.50 is below the threshold 0.80"]}))
    gate, reasons = gate_passed(tmp_path)
    assert gate is False and "threshold" in reasons[0]


def test_summarize_regression_gate():
    # a later stage scoring below its baseline fails the gate (tolerance 0) and passes
    # when the tolerance covers the drop - the brew loop's regression contract.
    rows = [{"words": 2, "repetition": 0.0, "truncated": False, "passed": p, "checks": {}, "expect": None} for p in (True, True, False)]
    baseline = {"pass_rate": 0.9, "job_id": "stage1"}
    s = E.summarize("demo", "stage2", rows, [], 0.0, baseline, 0.0)
    assert s["pass_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["gate"] is False and any("regression" in r for r in s["gate_reasons"])
    s2 = E.summarize("demo", "stage2", rows, [], 0.0, baseline, 0.5)
    assert s2["gate"] is True


def test_completion_metrics_pack():
    # length drift vs a reference answer
    m = E.completion_metrics("one two three four", reference="one two", truncated=False)
    assert m["words"] == 4
    assert m["length_ratio"] == pytest.approx(2.0)
    assert m["length_drift"] == pytest.approx(1.0)  # |4-2|/2
    assert m["stopped_cleanly"] is True
    assert m["format_json"] is None and m["contains"] is None and m["regex"] is None  # not declared

    # length drift vs a declared target_words (no reference -> no ratio)
    m2 = E.completion_metrics("a b c", expect={"target_words": 6})
    assert m2["length_drift"] == pytest.approx(0.5)  # |3-6|/6
    assert m2["length_ratio"] is None

    # declared checks are reported in the pack
    m3 = E.completion_metrics('{"a": 1}', expect={"format": "json", "contains": "a", "regex": r"\d", "min_words": 1, "max_words": 9})
    assert m3["format_json"] is True and m3["contains"] is True and m3["regex"] is True
    assert m3["min_words"] is True and m3["max_words"] is True

    # truncation marks a clean stop as False
    assert E.completion_metrics("hi", truncated=True)["stopped_cleanly"] is False


def test_summarize_shape():
    rows = [
        {"words": 5, "repetition": 0.0, "truncated": False, "passed": True, "checks": {"format_json": True}, "expect": {"format": "json"}, "length_drift": 0.2},
        {"words": 2, "repetition": 0.5, "truncated": True, "passed": False, "checks": {}, "expect": None, "length_drift": None},
    ]
    s = E.summarize("demo", "job1", rows, [12.5], 0.8, None, 0.0)
    assert s["n"] == 2 and s["passed"] == 1
    assert s["pass_rate"] == 0.5
    assert s["metrics"]["mean_words"] == pytest.approx(3.5)
    assert s["metrics"]["truncated"] == 1
    assert s["metrics"]["json_format_rate"] == 1.0
    assert s["metrics"]["mean_length_drift"] == pytest.approx(0.2)
    assert s["metrics"]["clean_stop_rate"] == pytest.approx(0.5)
    assert s["perplexity"] == {"n": 1, "mean": 12.5}
    assert s["gate"] is False  # 0.5 < 0.8

def test_summarize_reports_items_that_failed_only_on_truncation():
    """A run that failed only because the token budget was too small must say so.

    Otherwise "pass_rate 0.33 is below the threshold" reads like a quality regression
    when the model's answers were actually correct but cut off.
    """
    rows = [
        # failed only on truncation: every other check passed
        {"words": 78, "repetition": 0.0, "truncated": True, "passed": False,
         "checks": {"contains": True, "not_truncated": False}, "expect": {"contains": "x"}, "length_drift": None},
        # failed on content too: not a truncation-only failure
        {"words": 12, "repetition": 0.0, "truncated": True, "passed": False,
         "checks": {"contains": False, "not_truncated": False}, "expect": {"contains": "x"}, "length_drift": None},
        # passed
        {"words": 27, "repetition": 0.0, "truncated": False, "passed": True,
         "checks": {"contains": True, "not_truncated": True}, "expect": {"contains": "x"}, "length_drift": None},
    ]
    s = E.summarize("demo", "job1", rows, [], 0.8, None, 0.0)
    assert s["metrics"]["truncated"] == 2
    assert s["metrics"]["failed_only_on_truncation"] == 1
    assert s["metrics"]["truncated_prompts"]
    # the gate reason must explain the truncation, not just the low pass rate
    assert any("max_new_tokens" in r for r in s["gate_reasons"])

def test_summarize_does_not_blame_truncation_when_the_gate_passes():
    """No truncation hint when the run passed anyway."""
    rows = [
        {"words": 78, "repetition": 0.0, "truncated": True, "passed": False,
         "checks": {"contains": True, "not_truncated": False}, "expect": {"contains": "x"}, "length_drift": None},
        {"words": 27, "repetition": 0.0, "truncated": False, "passed": True,
         "checks": {"contains": True, "not_truncated": True}, "expect": {"contains": "x"}, "length_drift": None},
    ]
    s = E.summarize("demo", "job1", rows, [], 0.5, None, 0.0)
    assert s["gate"] is True
    assert not any("max_new_tokens" in r for r in s["gate_reasons"])
    # the metric is still reported, it is only the gate hint that is conditional
    assert s["metrics"]["failed_only_on_truncation"] == 1


# -- suite loading -----------------------------------------------------------


def test_reference_perplexity_uniform_logits():
    """reference_perplexity math on a stub: uniform logits over V tokens -> perplexity V."""
    import torch
    import torch.nn as nn

    class FakeLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, input_ids):
            class Out:
                pass

            out = Out()
            out.logits = torch.zeros(1, input_ids.shape[1], 10)  # uniform over 10 -> ppl 10
            return out

    class FakeTok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [5, 6, 7, 8]}

    ppl = E.reference_perplexity(FakeLM(), FakeTok(), "whatever", max_tokens=8)
    assert ppl == pytest.approx(10.0, rel=1e-3)


def test_reference_perplexity_too_short_is_none():
    class FakeTok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [5]}  # < 2 tokens

    class FakeLM:
        def parameters(self):
            return iter([])

    assert E.reference_perplexity(FakeLM(), FakeTok(), "x") is None


def test_load_suite_yaml_and_defaults(tmp_path):
    p = tmp_path / "suite.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "name": "demo",
                "defaults": {"max_new_tokens": 64},
                "items": [{"prompt": "hi"}, {"messages": [{"role": "user", "content": "yo"}]}],
            }
        ),
        encoding="utf-8",
    )
    suite = E.load_suite(p)
    assert suite["name"] == "demo"
    assert len(suite["items"]) == 2
    assert all(it["max_new_tokens"] == 64 for it in suite["items"])


def test_load_suite_accepts_bare_prompt_list(tmp_path):
    p = tmp_path / "suite.json"
    p.write_text(json.dumps({"prompts": ["one", "two"]}), encoding="utf-8")
    suite = E.load_suite(p)
    assert [it["prompt"] for it in suite["items"]] == ["one", "two"]


def test_load_suite_rejects_empty(tmp_path):
    p = tmp_path / "suite.yaml"
    p.write_text(yaml.safe_dump({"items": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        E.load_suite(p)


# -- end to end (loads the tiny model; slow) ---------------------------------


@pytest.mark.slow
def test_run_eval_end_to_end(tmp_path, tiny_model, tiny_model_dir):
    import shutil

    from brewery_ai.train.config import build_job
    from brewery_ai.train.eval import run_eval

    rd = tmp_path / "run"
    (rd / "data").mkdir(parents=True)
    (rd / "data/train.jsonl").write_text("", encoding="utf-8")
    job, _rep = build_job(
        model=tiny_model, project="t", method="full", objective="sft",
        train_path="data/train.jsonl", eval_path=None, num_train=1, bf16=False,
        overrides={"max_seq_len": 64, "effective_batch": 1, "micro_batch_size": 1, "optimizer": "adamw_torch", "epochs": 1},
        expert_override=True,
    )
    job.job_id = "evalrun"
    job.save(rd / "job.yaml")
    shutil.copytree(tiny_model_dir, rd / "final")  # eval needs weights, not a trained checkpoint

    suite = rd / "suite.yaml"
    suite.write_text(
        yaml.safe_dump(
            {
                "name": "toy",
                "defaults": {"max_new_tokens": 8},
                "items": [
                    {"prompt": "Say hello.", "expect": {"min_words": 0}},
                    {"prompt": "Answer in JSON.", "expect": {"format": "json", "allow_truncated": True}},
                    {"prompt": "One plus one?", "reference": "Two."},
                ],
            }
        ),
        encoding="utf-8",
    )

    summary = run_eval(rd, suite, "eval.jsonl", "eval_summary.json", threshold=0.0)
    assert summary["n"] == 3
    assert summary["job_id"] == "evalrun"
    assert isinstance(summary["gate"], bool)
    assert summary["gate"] is True  # threshold 0.0
    assert (rd / "eval.jsonl").exists() and (rd / "eval_summary.json").exists()

    rows = [json.loads(line) for line in (rd / "eval.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 3
    assert all("completion" in r and "passed" in r for r in rows)
    # the reference item produced a perplexity
    assert rows[2].get("perplexity", 0) > 0

    # a baseline that is far ahead flips the gate off (regression)
    summary2 = run_eval(rd, suite, "eval.jsonl", "eval_summary.json", threshold=0.0, baseline={"pass_rate": 1.0}, tolerance=0.0)
    assert summary2["gate"] is False
    assert any("regression" in r for r in summary2["gate_reasons"])


# -- AI rubric judging (P1.3) --------------------------------------------------


class FakeJudge:
    provider = "fake"
    label = "fake-judge"

    def __init__(self, score=5):
        self.score = score
        self.calls = 0

    def complete(self, system, prompt, **kw):
        self.calls += 1
        return json.dumps({"score": self.score, "reason": "meets the rubric"})


def test_judge_single_scores():
    from brewery_ai.data import synth

    b = FakeJudge(score=4)
    assert synth.judge_single(b, "q", "a", "rubric") == {"score": 4, "reason": "meets the rubric"}
    assert b.calls == 1


def test_judge_single_rejects_out_of_range():
    from brewery_ai.data import synth

    class BadJudge:
        label = "bad"

        def complete(self, system, prompt, **kw):
            return json.dumps({"score": 99, "reason": "x"})

    from brewery_ai.backends.base import BackendError

    with pytest.raises(BackendError, match="unexpected score"):
        synth.judge_single(BadJudge(), "q", "a", "r")


def test_judge_completions_caches_identical_answers():
    from brewery_ai.data import synth

    b = FakeJudge(score=5)
    cache: dict = {}
    items = [{"prompt": "p", "completion": "c"}, {"prompt": "p", "completion": "c"}, {"prompt": "p2", "completion": "c"}]
    out = synth.judge_completions(b, items, "rubric", cache=cache)
    assert [o["cached"] for o in out] == [False, True, False]
    assert b.calls == 2  # the duplicate was served from cache
    assert len(cache) == 2


def _stage_completed_run(project, job_id, eval_rows, summary):
    run_dir = project.runs_dir / job_id
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text(json.dumps({"state": "completed"}))
    (run_dir / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in eval_rows))
    (run_dir / "eval_summary.json").write_text(json.dumps(summary))
    project.state.jobs.append({"job_id": job_id, "state": "completed", "run_dir": str(run_dir), "modality": "text", "objective": "sft", "method": "lora"})
    project.save()
    return run_dir


def _eval_rows(n):
    return [{"index": i, "prompt": f"q{i}", "completion": f"a{i}", "words": 2, "repetition": 0.0, "truncated": False, "passed": True, "checks": {}, "expect": None} for i in range(n)]


def _tool_ctx(project, ui, backend):
    from brewery_ai.agent.tools.base import ToolContext
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.settings import Settings

    return ToolContext(project=project, ui=ui, settings=Settings(), backend=backend, jobs=JobManager(project))


def test_judge_eval_tool_merges_ai_gate(project, fake_ui):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    run_dir = _stage_completed_run(project, "judgejob", _eval_rows(2), {"gate": True, "pass_rate": 1.0, "n": 2, "passed": 2})
    backend = FakeJudge(score=5)
    ctx = _tool_ctx(project, fake_ui, backend)

    text, err = run_tool(ToolCall("x", "judge_eval", {"job_id": "judgejob", "rubric": "be helpful", "threshold": 4}), ctx)
    assert not err, text
    out = json.loads(text)
    assert out["gate"] is True and out["mean_score"] == 5.0 and out["ai_pass_rate"] == 1.0
    summary = json.loads((run_dir / "eval_summary.json").read_text())
    assert summary["ai_judge"]["n"] == 2 and summary["gate"] is True
    assert (project.data_dir / "judge_cache.json").exists()

    # re-running with the same rubric is free: every verdict comes from cache
    calls_before = backend.calls
    text2, err2 = run_tool(ToolCall("y", "judge_eval", {"job_id": "judgejob", "rubric": "be helpful"}), ctx)
    assert not err2, text2
    assert backend.calls == calls_before


def test_judge_eval_tool_low_score_fails_gate(project, fake_ui):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    run_dir = _stage_completed_run(project, "lowjob", _eval_rows(2), {"gate": True, "pass_rate": 1.0, "n": 2, "passed": 2})
    ctx = _tool_ctx(project, fake_ui, FakeJudge(score=2))
    text, err = run_tool(ToolCall("x", "judge_eval", {"job_id": "lowjob", "rubric": "strict", "threshold": 4}), ctx)
    assert not err, text
    out = json.loads(text)
    assert out["gate"] is False and out["mean_score"] == 2.0
    summary = json.loads((run_dir / "eval_summary.json").read_text())
    assert summary["ai_judge"]["gate"] is False and summary["gate"] is False


# -- failure clustering (P2.1) -------------------------------------------------


def test_cluster_failures_categories():
    from brewery_ai.train.eval import cluster_failures

    rows = [
        {"index": 0, "passed": False, "checks": {"format_json": False}, "repetition": 0.0, "prompt": "give json", "completion": "not json"},
        {"index": 1, "passed": False, "checks": {"contains": False}, "repetition": 0.0, "prompt": "include flour", "completion": "no mention"},
        {"index": 2, "passed": False, "checks": {"not_truncated": False}, "repetition": 0.0, "prompt": "long", "completion": "cuts off"},
        {"index": 3, "passed": True, "checks": {}, "repetition": 0.8, "prompt": "loop", "completion": "the the the the"},
        {"index": 4, "passed": True, "checks": {}, "repetition": 0.0, "length_drift": 0.9, "prompt": "length", "completion": "way too long"},
        {"index": 5, "passed": True, "checks": {}, "repetition": 0.0, "prompt": "fine", "completion": "good"},
    ]
    judgments = [{"index": 5, "score": 2, "reason": "off topic"}]
    report = cluster_failures(rows, judgments, quality_threshold=4)
    cats = report["categories"]
    assert cats["format"]["count"] == 1
    assert cats["instruction"]["count"] == 1
    assert cats["truncation"]["count"] == 1
    assert cats["repetition"]["count"] == 1  # passed, but degenerate
    assert cats["length_drift"]["count"] == 1
    assert cats["quality"]["count"] == 1  # from the AI verdict
    assert report["n_rows"] == 6 and report["n_failed"] == 3
    # deterministic: the same input yields the same report
    assert cluster_failures(rows, judgments, quality_threshold=4) == report


def test_classify_failures_tool(project, fake_ui):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    rows = [
        {"index": 0, "passed": False, "checks": {"format_json": False}, "repetition": 0.0, "prompt": "json please", "completion": "nope"},
        {"index": 1, "passed": True, "checks": {}, "repetition": 0.9, "prompt": "hi", "completion": "la la la la"},
    ]
    summary = {"gate": False, "ai_judge": {"judgments": [{"index": 1, "score": 2, "reason": "rambling"}]}}
    _stage_completed_run(project, "failjob", rows, summary)
    ctx = _tool_ctx(project, fake_ui, None)
    text, err = run_tool(ToolCall("x", "classify_failures", {"job_id": "failjob"}), ctx)
    assert not err, text
    report = json.loads(text)
    assert report["categories"]["format"]["count"] == 1
    assert report["categories"]["repetition"]["count"] == 1
    assert report["categories"]["quality"]["count"] == 1
    assert report["n_failed"] == 1


def test_generate_fixup_data_tool(project, fake_ui, monkeypatch):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall
    from brewery_ai.data import synth

    rows = [
        {"index": 0, "passed": False, "checks": {"format_json": False}, "repetition": 0.0, "prompt": "json", "completion": "no"},
        {"index": 1, "passed": True, "checks": {}, "repetition": 0.9, "prompt": "hi", "completion": "la la la"},
    ]
    _stage_completed_run(project, "fixjob", rows, {"gate": False})
    project.state.synthetic_terms_ack = True  # skip the one-time consent confirm
    project.save()

    briefs = []

    def fake_generate(backend, spec, *, on_progress=None, on_batch=None, batch_size=4, effort=None, workers=None):
        briefs.append(spec.brief)
        recs = [{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]} for _ in range(spec.count)]
        if on_batch:
            on_batch(recs)
        return recs, {"n": len(recs)}

    monkeypatch.setattr(synth, "generate", fake_generate)

    class StubBackend:
        label = "stub"

    ctx = _tool_ctx(project, fake_ui, StubBackend())
    text, err = run_tool(ToolCall("x", "generate_fixup_data", {"job_id": "fixjob", "name": "fixup", "per_category": 3}), ctx)
    assert not err, text
    out = json.loads(text)
    assert out["dataset"] == "fixup" and out["added"] == 6  # 2 categories x 3
    assert set(out["categories"]) == {"format", "repetition"}
    assert "fixup" in project.state.datasets and project.state.datasets["fixup"].synthetic
    assert any("JSON" in b for b in briefs)  # the format brief targets JSON
    # the manifest links the dataset back to the eval run and its categories
    src = project.state.datasets["fixup"].sources[-1]
    assert src["type"] == "fixup" and src["from_job"] == "fixjob" and set(src["categories"]) == {"format", "repetition"}


def test_generate_fixup_data_no_failures(project, fake_ui):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    rows = [{"index": 0, "passed": True, "checks": {}, "repetition": 0.0, "prompt": "p", "completion": "c"}]
    _stage_completed_run(project, "okjob", rows, {"gate": True})
    project.state.synthetic_terms_ack = True
    project.save()
    ctx = _tool_ctx(project, fake_ui, None)
    text, err = run_tool(ToolCall("x", "generate_fixup_data", {"job_id": "okjob", "name": "fixup"}), ctx)
    assert err and "no failures to fix" in text