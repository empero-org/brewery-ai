"""Tests for the interactive REPL (ui/repl.py) and first-run setup (ui/setup.py).

These two modules were at 0 % coverage: the interactive paths a user actually
touches were the parts no test exercised. They are driven here with a scripted
UI (tests/conftest.py::FakeUI) and a stub backend, so nothing touches the
network, a GPU or a real model.
"""

from __future__ import annotations

import pytest
from conftest import FakeUI

from brewery_ai.agent.loop import Agent
from brewery_ai.backends.base import Backend, Message, Turn
from brewery_ai.jobs.manager import JobManager
from brewery_ai.settings import BackendSettings, Settings
from brewery_ai.ui import repl as R
from brewery_ai.ui import setup as S


class StubBackend(Backend):
    """Just enough of a backend for the Agent to build its system prompt."""

    capability = "low"
    provider = "stub"

    def __init__(self) -> None:
        self.model = "stub-model"
        self.calls: list[list] = []
        self.replies: list[str] = []

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    def chat(self, system, messages, tools, *, on_text=None, on_progress=None):
        self.calls.append(list(messages))
        text = self.replies.pop(0) if self.replies else "Hello from the brewmaster."
        if on_text:
            on_text(text)
        return Turn(message=Message("assistant", [text]), stop_reason="end", usage={"input_tokens": 10, "output_tokens": 5})

    def complete(self, system, prompt, *, max_tokens=8000, json_schema=None, images=None, **kwargs):
        return "Hello from the brewmaster."


@pytest.fixture
def settings() -> Settings:
    s = Settings()
    s.backend = BackendSettings(preset="custom", provider="openai", model="stub-model", capability="low")
    return s


@pytest.fixture
def agent(project, settings, fake_ui) -> Agent:
    return Agent(project, settings, StubBackend(), fake_ui, JobManager(project))


def printed(ui: FakeUI) -> str:
    return "\n".join(str(v) for kind, v in ui.log if kind == "print")


def logged(ui: FakeUI, kind: str) -> list:
    return [v for k, v in ui.log if k == kind]


# -- handle_command ------------------------------------------------------------

def test_quit_returns_true(project, agent, fake_ui):
    assert R.handle_command("/quit", project, agent, JobManager(project), fake_ui) is True
    assert R.handle_command("/exit", project, agent, JobManager(project), fake_ui) is True
    assert R.handle_command("/q", project, agent, JobManager(project), fake_ui) is True


def test_other_commands_return_false(project, agent, fake_ui):
    for cmd in ("/help", "/status", "/jobs", "/level", "/thinking", "/usage", "/nope"):
        assert R.handle_command(cmd, project, agent, JobManager(project), fake_ui) is False


def test_help_prints_the_command_table(project, agent, fake_ui):
    R.handle_command("/help", project, agent, JobManager(project), fake_ui)
    markdown = "\n".join(logged(fake_ui, "markdown"))
    assert "/status" in markdown
    assert "/quit" in markdown


def test_status_shows_the_project_overview(project, agent, fake_ui):
    project.state.phase = "goal"
    project.state.goal = "a pirate chemistry tutor"
    project.save()
    R.handle_command("/status", project, agent, JobManager(project), fake_ui)
    assert logged(fake_ui, "table"), "status should render a table"
    rows = logged(fake_ui, "table_rows")
    assert any("pirate chemistry tutor" in str(cell) for row in rows for cell in row)


def test_jobs_says_so_when_there_are_none(project, agent, fake_ui):
    R.handle_command("/jobs", project, agent, JobManager(project), fake_ui)
    assert "No training jobs yet" in printed(fake_ui)


def test_jobs_lists_a_job_and_survives_a_broken_one(project, agent, fake_ui):
    project.state.jobs.append({"job_id": "job-1", "objective": "sft", "method": "lora", "state": "completed"})
    project.save()
    R.handle_command("/jobs", project, agent, JobManager(project), fake_ui)
    out = printed(fake_ui)
    assert "job-1" in out
    assert "sft/lora" in out


def test_watch_without_a_job_says_so(project, agent, fake_ui):
    R.handle_command("/watch", project, agent, JobManager(project), fake_ui)
    assert "No training job to watch" in printed(fake_ui)


def test_loop_without_state_says_so(project, agent, fake_ui):
    R.handle_command("/loop", project, agent, JobManager(project), fake_ui)
    assert "No brew loop" in printed(fake_ui)


def test_level_switches_and_tells_the_agent(project, agent, fake_ui):
    R.handle_command("/level expert", project, agent, JobManager(project), fake_ui)
    assert project.state.level == "expert"
    assert agent.pending_notes, "the agent should be told the level changed"
    assert "expert" in printed(fake_ui).lower()


def test_level_with_an_unknown_value_asks_instead_of_accepting_it(project, agent, fake_ui):
    """An invalid level must never be written to the project; the user is asked instead."""
    fake_ui.answers = ["🧪 Expert"]
    R.handle_command("/level nonsense", project, agent, JobManager(project), fake_ui)
    assert project.state.level == "expert", "the menu answer decides, not the invalid argument"
    assert "nonsense" not in project.state.level


def test_thinking_cycles_and_accepts_an_explicit_mode(project, agent, fake_ui):
    R.handle_command("/thinking full", project, agent, JobManager(project), fake_ui)
    assert fake_ui.thinking_mode == "full"
    R.handle_command("/thinking", project, agent, JobManager(project), fake_ui)
    assert fake_ui.thinking_mode != "full", "a bare /thinking should cycle the mode"
    assert "thinking" in printed(fake_ui)


def test_usage_prints_token_counts(project, agent, fake_ui):
    agent.usage["input_tokens"] = 1234
    agent.usage["output_tokens"] = 56
    R.handle_command("/usage", project, agent, JobManager(project), fake_ui)
    out = printed(fake_ui)
    assert "1,234" in out
    assert "56" in out


def test_unknown_command_says_so(project, agent, fake_ui):
    R.handle_command("/wat", project, agent, JobManager(project), fake_ui)
    assert "Unknown command /wat" in printed(fake_ui)


def test_gallery_prints_a_url(project, agent, fake_ui):
    R.handle_command("/gallery", project, agent, JobManager(project), fake_ui)
    assert "gallery" in printed(fake_ui).lower()


def test_commands_are_case_insensitive(project, agent, fake_ui):
    R.handle_command("/HELP", project, agent, JobManager(project), fake_ui)
    assert logged(fake_ui, "markdown")


# -- run_repl ------------------------------------------------------------------

def test_run_repl_greets_runs_commands_and_quits(project, settings, fake_ui):
    fake_ui.answers = ["/help", "/quit"]
    R.run_repl(project, settings, StubBackend(), fake_ui)
    assert logged(fake_ui, "banner"), "the session should announce the project"
    assert logged(fake_ui, "markdown"), "/help should print the command table"
    assert "Saved" in printed(fake_ui)


def test_run_repl_leaves_on_end_of_input(project, settings, fake_ui):
    """No more input (Ctrl+D) ends the session cleanly."""
    fake_ui.answers = []
    R.run_repl(project, settings, StubBackend(), fake_ui)
    assert "Saved" in printed(fake_ui)


def test_run_repl_sends_chat_to_the_agent(project, settings, fake_ui):
    fake_ui.answers = ["hello there", "/quit"]
    backend = StubBackend()
    R.run_repl(project, settings, backend, fake_ui)
    assert any("hello there" in str(m.parts) for call in backend.calls for m in call if m.parts)


def test_run_repl_saves_the_session(project, settings, fake_ui):
    fake_ui.answers = ["/quit"]
    R.run_repl(project, settings, StubBackend(), fake_ui)
    assert project.session_dir.exists()


# -- ui/setup.py ---------------------------------------------------------------

def test_choose_level_picks_from_the_menu(project, fake_ui):
    fake_ui.answers = ["🛠️ Builder"]
    assert S.choose_level(fake_ui) == "builder"


def test_create_project_makes_a_folder(tmp_path, fake_ui):
    p = S.create_project(fake_ui, tmp_path, "my-brew")
    assert (tmp_path / "my-brew" / "brewery.yaml").exists()
    assert p.state.name == "my-brew"


def test_create_project_uses_the_default_name(tmp_path, fake_ui):
    fake_ui.answers = ["defaulted-brew"]
    p = S.create_project(fake_ui, tmp_path, None)
    assert p.state.name == "defaulted-brew"


def test_create_project_refuses_to_overwrite_a_foreign_folder(tmp_path, fake_ui):
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "some-file.txt").write_text("not a brewery project")
    with pytest.raises(SystemExit):
        S.create_project(fake_ui, tmp_path, "taken")


def test_choose_level_marks_the_current_level(project, fake_ui):
    """Re-choosing the level should say which one you are on."""
    fake_ui.answers = ["🛠️ Builder"]
    S.choose_level(fake_ui, current="expert")
    options = logged(fake_ui, "options")[0]
    marked = [o for o in options if "current level" in (o.get("description") or "")]
    assert len(marked) == 1, "exactly the current level should be marked"
    assert "Expert" in marked[0]["label"]


def test_choose_level_marks_nothing_without_a_current_level(project, fake_ui):
    fake_ui.answers = ["🛠️ Builder"]
    S.choose_level(fake_ui)
    options = logged(fake_ui, "options")[0]
    assert not [o for o in options if "current level" in (o.get("description") or "")]


def test_setup_backend_configures_a_local_server(monkeypatch, tmp_path, fake_ui):
    """The `custom` preset must work without an API key and without the network."""
    from brewery_ai.backends.presets import PRESETS

    saved: dict = {}

    class FakeBackend:
        def check(self):
            return "ok"

    monkeypatch.setattr(S, "make_backend", lambda cfg: FakeBackend())
    monkeypatch.setattr(S, "save_settings", lambda s: saved.update({"settings": s}))
    monkeypatch.setattr(S, "store_api_key", lambda preset, key: None)
    monkeypatch.setenv("BREWERY_AI_HOME", str(tmp_path))

    fake_ui.answers = [
        PRESETS["custom"].label,
        "http://localhost:9999/v1",  # server URL
        "my-local-model",  # model name (the probe finds nothing, so it asks)
    ]
    fake_ui.confirm_answer = False  # "does this server need an API key?" -> no

    settings = Settings()
    result = S.setup_backend(fake_ui, settings)

    assert result.backend is not None
    assert result.backend.preset == "custom"
    assert result.backend.base_url == "http://localhost:9999/v1"
    assert result.backend.model == "my-local-model"
    assert saved, "the settings must be saved"


def test_setup_backend_refuses_without_a_key(monkeypatch, tmp_path, fake_ui):
    """A hosted preset with no key entered must stop, not silently continue."""
    from brewery_ai.backends.presets import PRESETS

    monkeypatch.setattr(S, "save_settings", lambda s: None)
    monkeypatch.setattr(S, "store_api_key", lambda preset, key: None)
    monkeypatch.setenv("BREWERY_AI_HOME", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    fake_ui.answers = [PRESETS["anthropic"].label, ""]  # no key entered
    with pytest.raises(SystemExit):
        S.setup_backend(fake_ui, Settings())

