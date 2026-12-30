"""CLI ergonomics: eval --max-new-tokens, default prompts for brewery test, doctor summary."""

import pytest

from brewery_ai import cli
from brewery_ai.train.infer import DEFAULT_PROMPTS, _resolve_prompts


def test_eval_run_accepts_max_new_tokens():
    parser = cli._parser()
    args = parser.parse_args(["eval", "run", "run_dir", "--suite", "suite.json", "--max-new-tokens", "32"])
    assert args.max_new_tokens == 32
    args = parser.parse_args(["eval", "run", "run_dir", "--suite", "suite.json"])
    assert args.max_new_tokens is None


def test_test_prompts_flag_is_optional():
    parser = cli._parser()
    args = parser.parse_args(["test", "run_dir", "--out", "out.json"])
    assert args.prompts is None


def test_resolve_prompts_prefers_the_explicit_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    explicit = tmp_path / "my.json"
    explicit.write_text("[\"explicit\"]", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "prompts.json").write_text("[\"from run dir\"]", encoding="utf-8")
    assert _resolve_prompts(run_dir, str(explicit)) == ["explicit"]
    assert _resolve_prompts(run_dir, None) == ["from run dir"]


def test_resolve_prompts_falls_back_to_cwd_then_builtin(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assert _resolve_prompts(run_dir, None) == DEFAULT_PROMPTS
    (tmp_path / "prompts.json").write_text("[\"from cwd\"]", encoding="utf-8")
    assert _resolve_prompts(run_dir, None) == ["from cwd"]


def test_prompt_files_accept_jsonl_and_message_records(tmp_path):
    from brewery_ai.train.infer import _load_prompts, _messages

    jsonl = tmp_path / "prompts.jsonl"
    jsonl.write_text('{"messages": [{"role": "user", "content": "hi"}]}\n{"prompt": "yo"}\n', encoding="utf-8")
    rows = _load_prompts(jsonl)
    assert rows == [{"messages": [{"role": "user", "content": "hi"}]}, {"prompt": "yo"}]
    assert _messages(rows[0], None) == [{"role": "user", "content": "hi"}]
    assert _messages(rows[1], None) == [{"role": "user", "content": "yo"}]
    assert _messages("plain text", None) == [{"role": "user", "content": "plain text"}]


def test_classify_error_gives_a_config_hint_for_invalid_jobs():
    from brewery_ai.train.status import classify_error

    kind, hint = classify_error("invalid job file: 1 validation error for TrainJob\nbogus_field\n  Extra inputs are not permitted [type=extra_forbidden]")
    assert kind == "config" and "job file" in hint
    kind, _ = classify_error("ValueError: invalid job: FSDP sharding needs at least 2 GPUs")
    assert kind == "config"


def test_estimate_span_uses_minutes_under_an_hour():
    from brewery_ai.cli import _format_span

    assert _format_span(0.005, 0.008) == "0.3-0.5 min"
    assert _format_span(0.5, 0.9) == "30.0-54.0 min"
    assert _format_span(2.0, 3.0) == "2.00-3.00 h"


def test_invalid_prompts_file_raises_a_clear_error(tmp_path):
    from brewery_ai.train.infer import _load_prompts

    bad = tmp_path / "prompts.json"
    bad.write_text("[{", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON or JSONL"):
        _load_prompts(bad)


def test_missing_run_dir_names_the_directory(tmp_path):
    from brewery_ai.train.infer import _load_run_job

    with pytest.raises(FileNotFoundError, match="is not a run directory"):
        _load_run_job(tmp_path / "nope")
