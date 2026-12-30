"""The one-time trust_remote_code confirmation gate on the start_training path."""

from types import SimpleNamespace

from brewery_ai.agent.tools.training import _remote_code_gate
from brewery_ai.project import ProjectState


class _Recorder:
    def __init__(self):
        self.infos = []
        self.confirms = []

    def info(self, message, title=None, style=None):
        self.infos.append((message, title, style))

    def confirm_or_raise(self, question, details=None):
        self.confirms.append(question)


def _make(state):
    rec = _Recorder()
    saved = []
    project = SimpleNamespace(state=state, save=lambda: saved.append(True))
    ctx = SimpleNamespace(ui=rec, project=project, confirm_or_raise=rec.confirm_or_raise)
    return ctx, rec, saved


def _info(trc, model_id="empero-ai/Quark-150M-128K-Base"):
    loading = {"trust_remote_code": trc} if trc is not None else {}
    return SimpleNamespace(id=model_id, profile=SimpleNamespace(loading=loading))


def test_gate_silent_for_standard_models():
    ctx, rec, saved = _make(ProjectState(name="t"))
    _remote_code_gate(ctx, _info(False))
    assert rec.confirms == [] and rec.infos == [] and saved == []


def test_gate_confirms_and_persists_ack_once():
    state = ProjectState(name="t")
    ctx, rec, saved = _make(state)
    _remote_code_gate(ctx, _info(True))
    assert len(rec.confirms) == 1 and "Quark" in rec.confirms[0]
    assert rec.infos and rec.infos[0][2] == "warning"
    assert state.trust_remote_code_ack is True and saved == [True]
    _remote_code_gate(ctx, _info(True))  # a second launch must not prompt again
    assert len(rec.confirms) == 1


def test_gate_profile_without_trust_key():
    ctx, rec, saved = _make(ProjectState(name="t"))
    _remote_code_gate(ctx, _info(None))
    assert rec.confirms == [] and saved == []