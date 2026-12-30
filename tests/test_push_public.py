"""W0.12: `brewery push --public` publishes to the internet with no confirmation.

The agent path asks the user (`tools/publish.py:186`); the CLI path did not
(`cli.py:319-328`). Two more holes in the same command: `--public` into an
existing *private* repo silently stayed private, and a read-only token escaped
as a raw `huggingface_hub` traceback.

The push is mocked end to end (`HfApi` is a fake), so nothing leaves the box.
"""

from __future__ import annotations

import types

import pytest

from brewery_ai import cli

# -- a fake Hugging Face Hub --------------------------------------------------

class FakeApi:
    """Records what the CLI asked the Hub to do."""

    calls: list[tuple[str, dict]] = []
    repos: dict[str, bool] = {}          # repo_id -> private?
    read_only: bool = False

    def __init__(self, token=None):
        self.token = token

    def _maybe_fail(self):
        if self.read_only:
            from huggingface_hub.errors import HfHubHTTPError

            response = types.SimpleNamespace(status_code=403, request=None, headers={}, text="Forbidden")
            raise HfHubHTTPError("Invalid credentials", response=response)

    def create_repo(self, **kw):
        self._maybe_fail()
        self.calls.append(("create_repo", kw))
        repo_id = kw["repo_id"]
        # the Hub keeps an existing repo's visibility: create_repo does not change it
        self.repos.setdefault(repo_id, bool(kw.get("private", True)))
        return types.SimpleNamespace(repo_id=repo_id)

    def repo_info(self, repo_id, repo_type=None):
        self._maybe_fail()
        self.calls.append(("repo_info", {"repo_id": repo_id}))
        if repo_id not in self.repos:
            from huggingface_hub.errors import RepositoryNotFoundError

            response = types.SimpleNamespace(status_code=404, request=None, headers={}, text="Not Found")
            raise RepositoryNotFoundError("not found", response=response)
        return types.SimpleNamespace(repo_id=repo_id, private=self.repos[repo_id])

    def update_repo_settings(self, repo_id, **kw):
        self._maybe_fail()
        self.calls.append(("update_repo_settings", {"repo_id": repo_id, **kw}))
        if "private" in kw:
            self.repos[repo_id] = bool(kw["private"])

    def upload_folder(self, **kw):
        self._maybe_fail()
        self.calls.append(("upload_folder", kw))


@pytest.fixture
def hub(monkeypatch):
    import huggingface_hub

    FakeApi.calls = []
    FakeApi.repos = {}
    FakeApi.read_only = False
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setenv("HF_TOKEN", "hf_faketoken")
    monkeypatch.setattr("brewery_ai.data.hub.hf_token", lambda: "hf_faketoken")
    return FakeApi


# -- the gate ----------------------------------------------------------------

def test_push_public_refuses_without_a_confirmation(hub, tmp_path, capsys):
    """`--public` puts the model on the internet: it must not happen by accident."""
    rc = cli.main(["push", str(tmp_path), "--repo", "me/model", "--public"])
    out = capsys.readouterr().out
    assert rc != 0
    assert "public" in out.lower()
    assert [c for c in hub.calls if c[0] == "upload_folder"] == [], "it uploaded without a confirmation"


def test_push_private_needs_no_confirmation(hub, tmp_path):
    """A private repo is the safe default and must stay a one-liner."""
    assert cli.main(["push", str(tmp_path), "--repo", "me/model"]) == 0
    assert [c for c in hub.calls if c[0] == "upload_folder"]


def test_push_public_with_the_confirmation_uploads(hub, tmp_path):
    assert cli.main(["push", str(tmp_path), "--repo", "me/model", "--public", "--yes"]) == 0
    uploads = [c for c in hub.calls if c[0] == "upload_folder"]
    assert len(uploads) == 1
    created = [c for c in hub.calls if c[0] == "create_repo"]
    assert created and created[0][1]["private"] is True, "create privately, then make public after the upload"


def test_the_agent_path_confirms_before_it_pushes(monkeypatch):
    """The agent already asks the user; it must not be asked to pass --yes by hand."""
    import brewery_ai.agent.tools.publish as publish_mod

    seen: list[list[str]] = []

    class _Null:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeJobs:
        def run_worker(self, job_id, args, **kw):
            seen.append(list(args))
            return '{"url": "https://huggingface.co/me/model"}'

    state = types.SimpleNamespace(
        exports=[{"job_id": "j1", "repo_id": "me/model", "repo_name": "model", "kind": "adapter", "size_gb": 0.1}],
        uploads=[], phase="", compute=types.SimpleNamespace(kind="local"), save=lambda: None,
    )

    class FakeCtx:
        project = types.SimpleNamespace(
            state=state,
            job=lambda job_id: {"job_id": job_id, "run_dir": "/tmp/j1", "base_model": "base/model"},
            save=lambda: None,
        )
        jobs = FakeJobs()
        ui = types.SimpleNamespace(activity=lambda *a, **k: _Null(), markdown=lambda *a, **k: None)

        def confirm_or_raise(self, *a, **k):
            return None

    ctx = FakeCtx()
    monkeypatch.setattr(publish_mod, "whoami", lambda: {"logged_in": True, "token_role": "write", "user": "me"})
    monkeypatch.setattr(publish_mod, "get_model", lambda *a, **k: types.SimpleNamespace(
        license=types.SimpleNamespace(name="apache-2.0", noncommercial=False), id="base/model"))
    monkeypatch.setattr(publish_mod, "check_repo_name", lambda *a, **k: [])
    monkeypatch.setattr(publish_mod, "TrainJob", types.SimpleNamespace(
        load=lambda p: types.SimpleNamespace(base_model="base/model")))

    out = publish_mod.upload_to_hf(ctx, {"repo_id": "me/model", "private": False})
    assert out["private"] is False
    assert seen, "the agent did not push"
    assert "--yes" in seen[0], f"the agent push is not confirmed: {seen[0]}"


# -- the existing private repo ------------------------------------------------

def test_public_push_into_an_existing_private_repo_is_not_silent(hub, tmp_path, capsys):
    """`--public` into a private repo used to stay private and say nothing."""
    hub.repos["me/model"] = True
    rc = cli.main(["push", str(tmp_path), "--repo", "me/model", "--public", "--yes"])
    out = capsys.readouterr().out
    assert rc == 0
    uploads = [c for c in hub.calls if c[0] == "upload_folder"]
    assert len(uploads) == 1, "the upload must still happen"
    # either it became public, or the user was told it did not
    assert hub.repos["me/model"] is False or "private" in out.lower()


def test_a_private_push_into_a_public_repo_is_refused(hub, tmp_path):
    """The dangerous direction stays blocked: private content must not land in a public repo."""
    hub.repos["me/model"] = False
    with pytest.raises(RuntimeError, match="PUBLIC"):
        from brewery_ai.train.export import push_folder

        push_folder(tmp_path, "me/model", private=True)
    assert [c for c in hub.calls if c[0] == "upload_folder"] == []


# -- the read-only token ------------------------------------------------------

def test_a_read_only_token_exits_with_a_readable_message(hub, tmp_path, capsys):
    """A read-only token used to escape as a raw huggingface_hub traceback."""
    hub.read_only = True
    rc = cli.main(["push", str(tmp_path), "--repo", "me/model", "--yes"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "traceback" not in out.lower()
    assert "write" in out.lower() or "token" in out.lower(), out


# -- the licence file ---------------------------------------------------------

def test_a_failed_licence_download_is_surfaced(tmp_path, monkeypatch):
    """A published derivative must not silently lose the licence file it needs."""
    import huggingface_hub

    import brewery_ai.train.export as export_mod

    def boom(model_id, name, token=None):
        raise OSError("hub unreachable")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", boom)

    missing: list[str] = []
    copied = export_mod.copy_license_files("base/model", ["LICENSE"], tmp_path, missing=missing)
    assert copied == []
    assert missing == ["LICENSE"], "the failure must be reported, not only logged"


def test_the_export_refuses_a_missing_required_licence(tmp_path, monkeypatch):
    """The report is what the user and the agent see: it must carry the failure."""
    import brewery_ai.train.export as export_mod
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    def fake_copy(model_id, names, out_dir, missing=None):
        # the download failed: the export must record which file it could not get
        if missing is not None:
            missing.extend(names)
        return []

    monkeypatch.setattr(export_mod, "copy_license_files", fake_copy)

    m = get_model("meta-llama/Llama-3.2-1B-Instruct")  # its licence requires files to be shipped
    job, _ = build_job(model=m, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=10, vram_gb=80.0)
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    job.save(run_dir / "job.yaml")

    with pytest.raises(ValueError, match="required licence") as exc:
        export_mod.export_run(run_dir, tmp_path / "out")
    assert "LICENSE.txt" in str(exc.value)
    assert "USE_POLICY.md" in str(exc.value)
    assert not (tmp_path / "out").exists()


def test_failed_public_upload_leaves_the_repository_private(hub, tmp_path, monkeypatch):
    from brewery_ai.train.export import push_folder

    hub.repos["me/model"] = True

    def fail_upload(**kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(hub, "upload_folder", fail_upload)
    with pytest.raises(RuntimeError, match="upload"):
        push_folder(tmp_path, "me/model", private=False)
    assert hub.repos["me/model"] is True
    assert not [call for call in hub.calls if call[0] == "update_repo_settings"]


def test_failed_public_visibility_change_restores_privacy(hub, tmp_path, monkeypatch):
    from brewery_ai.train.export import push_folder

    hub.repos["me/model"] = True

    def fail_public_switch(repo_id, **kwargs):
        if kwargs.get("private") is False:
            raise RuntimeError("could not change visibility")
        hub.repos[repo_id] = bool(kwargs.get("private", True))

    monkeypatch.setattr(hub, "update_repo_settings", fail_public_switch)
    with pytest.raises(RuntimeError, match="upload"):
        push_folder(tmp_path, "me/model", private=False)
    assert hub.repos["me/model"] is True
