"""Tests for P1.4: named, shareable eval suites (suites.py, agent tools, CLI)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from brewery_ai import suites  # type: ignore[attr-defined]


class _FakeProject:
    """Minimal stand-in for the suites helpers (they only need ``.root``)."""

    def __init__(self, root):
        self.root = Path(root)


# -- suites.py helpers -------------------------------------------------------


def test_suite_roundtrip(tmp_path):
    project = _FakeProject(tmp_path)
    assert suites.list_suites(project) == []
    suite = {"name": "demo", "items": [{"prompt": "hi", "expect": {"format": "json"}}]}
    path = suites.save_suite(project, "demo", suite)
    assert path.exists() and path.name == "demo.yaml"
    assert suites.list_suites(project) == ["demo"]
    loaded = suites.load_named(project, "demo")
    assert loaded["items"][0]["max_new_tokens"] == 256  # normalised default applied on read
    assert suites.load_file(path)["name"] == "demo"


def test_suite_name_validation(tmp_path):
    project = _FakeProject(tmp_path)
    for bad in ("../escape", "a b", "", "x" * 65, "-lead"):
        with pytest.raises(ValueError):
            suites.suite_path(project, bad)
    assert suites.suite_path(project, "ok.name-1_x").name == "ok.name-1_x.yaml"


def test_save_suite_rejects_bad_input(tmp_path):
    project = _FakeProject(tmp_path)
    with pytest.raises(ValueError):
        suites.save_suite(project, "empty", {"items": []})
    with pytest.raises(ValueError):
        suites.save_suite(project, "str", "not a dict")


def test_load_named_missing(tmp_path):
    project = _FakeProject(tmp_path)
    with pytest.raises(FileNotFoundError):
        suites.load_named(project, "nope")


# -- agent tools -------------------------------------------------------------


def _tool_ctx(project, ui, backend=None):
    from brewery_ai.agent.tools.base import ToolContext
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.settings import Settings

    return ToolContext(project=project, ui=ui, settings=Settings(), backend=backend, jobs=JobManager(project))


def test_save_and_list_eval_suite_tools(project, fake_ui):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    ctx = _tool_ctx(project, fake_ui)
    text, err = run_tool(ToolCall("x", "save_eval_suite", {"name": "pirate", "suite": {"items": [{"prompt": "Arr?"}]}}), ctx)
    assert not err, text
    out = json.loads(text)
    assert out["saved"] == "pirate" and out["items"] == 1
    assert (project.root / "eval_suites" / "pirate.yaml").exists()

    text, err = run_tool(ToolCall("y", "list_eval_suites", {}), ctx)
    assert not err, text
    assert {"name": "pirate", "items": 1} in json.loads(text)["suites"]

    # an invalid name is a ToolError, not a crash
    text, err = run_tool(ToolCall("z", "save_eval_suite", {"name": "bad name", "suite": {"items": [{"prompt": "x"}]}}), ctx)
    assert err and "names may only contain" in text


def test_run_eval_resolves_stored_suite_name(project, fake_ui):
    # suite_name is resolved before any worker call, so an unknown name fails
    # cleanly on a staged completed job without loading a model.
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    run_dir = project.runs_dir / "suitejob"
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text(json.dumps({"state": "completed"}))
    project.state.jobs.append({"job_id": "suitejob", "state": "completed", "run_dir": str(run_dir), "modality": "text", "objective": "sft", "method": "lora"})
    project.save()
    ctx = _tool_ctx(project, fake_ui)
    text, err = run_tool(ToolCall("x", "run_eval", {"job_id": "suitejob", "suite_name": "missing"}), ctx)
    assert err and "no eval suite named" in text


# -- CLI ---------------------------------------------------------------------


def test_cli_eval_add_list_show(tmp_path, capsys):
    from brewery_ai import cli
    from brewery_ai.project import Project

    proj = Project.create(tmp_path / "proj", "cli-brew")
    src = tmp_path / "suite.yaml"
    src.write_text(yaml.safe_dump({"name": "cli", "items": [{"prompt": "hello", "expect": {"min_words": 1}}]}), encoding="utf-8")

    assert cli.main(["--project", str(proj.root), "eval", "add", "cli", "--from", str(src)]) == 0
    assert "cli" in capsys.readouterr().out

    assert cli.main(["--project", str(proj.root), "eval", "list"]) == 0
    assert "cli" in capsys.readouterr().out

    assert cli.main(["--project", str(proj.root), "eval", "show", "cli"]) == 0
    assert "hello" in capsys.readouterr().out

    assert cli.main(["--project", str(proj.root), "eval", "show", "nope"]) == 1
    capsys.readouterr()


def test_cli_eval_add_rejects_bad_file(tmp_path, capsys):
    from brewery_ai import cli
    from brewery_ai.project import Project

    proj = Project.create(tmp_path / "proj2", "cli-brew2")
    src = tmp_path / "bad.yaml"
    src.write_text(yaml.safe_dump({"items": []}), encoding="utf-8")  # empty -> invalid
    assert cli.main(["--project", str(proj.root), "eval", "add", "x", "--from", str(src)]) == 1
    assert "non-empty" in capsys.readouterr().out