"""Persistent publication back-references for pushed models."""

from __future__ import annotations

import json
from types import SimpleNamespace

from brewery_ai import cli
from brewery_ai.models.registry import get_model, get_published_in, load_publications, record_publication, set_published_in
from brewery_ai.train.export import push_folder


def test_variant_published_in_setter_is_durable_shape():
    model = get_model("Qwen/Qwen3-0.6B")
    set_published_in(model.variant, "me/model", "https://huggingface.co/me/model", revision="abc123", published_at="2026-01-01T00:00:00+00:00")
    assert model.variant.published_in == {
        "hub_id": "me/model",
        "url": "https://huggingface.co/me/model",
        "revision": "abc123",
        "published_at": "2026-01-01T00:00:00+00:00",
    }


def test_record_publication_writes_project_and_run_records(tmp_path):
    project = tmp_path / "project"
    run_dir = tmp_path / "project" / "runs" / "job-1"
    project.mkdir()
    run_dir.mkdir(parents=True)
    record = record_publication(project, run_dir, "Qwen/Qwen3-0.6B", "me/model", "https://huggingface.co/me/model", revision="abc123")
    assert record["hub_id"] == "me/model" and record["revision"] == "abc123"
    assert get_published_in(project, "Qwen/Qwen3-0.6B")["url"] == "https://huggingface.co/me/model"
    run_record = json.loads((run_dir / "publication.json").read_text(encoding="utf-8"))
    assert run_record["variant_id"] == "Qwen/Qwen3-0.6B" and run_record["hub_id"] == "me/model"
    assert not list(project.glob(".publications.json.tmp-*"))
    assert "token" not in json.dumps(load_publications(project)).lower()


def test_record_publication_preserves_other_variants(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    record_publication(project, None, "a/model", "me/a", "https://huggingface.co/me/a")
    record_publication(project, None, "b/model", "me/b", "https://huggingface.co/me/b")
    assert set(load_publications(project)["publications"]) == {"a/model", "b/model"}


def test_push_folder_return_info_includes_revision(monkeypatch, tmp_path):
    import huggingface_hub

    class FakeApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, **kw):
            return SimpleNamespace(repo_id=kw["repo_id"])

        def repo_info(self, repo_id, repo_type=None):
            return SimpleNamespace(private=True)

        def upload_folder(self, **kw):
            return SimpleNamespace(oid="rev-123")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    info = push_folder(tmp_path, "me/model", return_info=True)
    assert info == {"url": "https://huggingface.co/me/model", "repo_id": "me/model", "revision": "rev-123"}
    assert push_folder(tmp_path, "me/model") == "https://huggingface.co/me/model"


def test_cli_push_records_publication(monkeypatch, tmp_path, capsys):
    project = tmp_path / "project"
    run_dir = project / "runs" / "job-1"
    folder = project / "export" / "model"
    project.mkdir()
    run_dir.mkdir(parents=True)
    folder.mkdir(parents=True)
    (project / "brewery.yaml").write_text("name: test\n", encoding="utf-8")
    monkeypatch.setattr("brewery_ai.data.hub.hf_token", lambda: "hf_faketoken")
    monkeypatch.setattr(
        "brewery_ai.train.export.push_folder",
        lambda *args, **kwargs: {"url": "https://huggingface.co/me/model", "repo_id": "me/model", "revision": "rev-1"},
    )
    code = cli.main(["--project", str(project), "push", str(folder), "--repo", "me/model", "--run-dir", str(run_dir)])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["url"] == "https://huggingface.co/me/model"
    assert get_published_in(project, "me/model")["revision"] == "rev-1"
    assert (run_dir / "publication.json").is_file()
