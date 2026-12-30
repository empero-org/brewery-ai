"""Context-window overflow: the session must shorten itself, not die.

A local server (llama.cpp, Ollama) has a small fixed window - 8k tokens is
typical - and the guided session's system prompt alone is several thousand. The
server then rejects the request with "exceeds the available context size". The
agent has to notice that, compact the history and try again.
"""

from __future__ import annotations

import pytest

from brewery_ai.agent.loop import Agent
from brewery_ai.backends.base import Backend, ContextOverflowError, Message, Turn
from brewery_ai.backends.openai_backend import is_context_overflow
from brewery_ai.jobs.manager import JobManager
from brewery_ai.settings import BackendSettings, Settings


class OverflowingBackend(Backend):
    """Rejects the first request as too long, then answers normally."""

    capability = "low"
    provider = "stub"

    def __init__(self, overflow_first: int = 1, reply: str = "All done.") -> None:
        self.model = "stub"
        self.context_budget_tokens = 8192
        self.overflow_first = overflow_first
        self.reply = reply
        self.calls = 0
        self.compacted = 0

    @property
    def label(self) -> str:
        return "stub:stub"

    def chat(self, system, messages, tools, *, on_text=None, on_progress=None) -> Turn:
        self.calls += 1
        if self.calls <= self.overflow_first:
            raise ContextOverflowError("the request no longer fits the model's context window: 9000 > 8192")
        if on_text:
            on_text(self.reply)
        return Turn(message=Message("assistant", [self.reply]), stop_reason="end")

    def complete(self, system, prompt, *, max_tokens=8000, json_schema=None, images=None, **kwargs) -> str:
        self.compacted += 1
        return "A short summary of the conversation so far."


@pytest.fixture
def settings() -> Settings:
    s = Settings()
    s.backend = BackendSettings(preset="custom", provider="openai", model="stub", capability="low")
    return s


def make(project, settings, ui, backend) -> Agent:
    return Agent(project, settings, backend, ui, JobManager(project))


# -- detecting the error -----------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "request (8332 tokens) exceeds the available context size (8192 tokens), try increasing it",
        "This model's maximum context length is 8192 tokens",
        "prompt is too long: 30000 tokens > 8192",
        "input is too long",
        "reduce the length of the messages",
    ],
)
def test_detects_a_context_overflow(text: str) -> None:
    assert is_context_overflow(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "the model server rejected the request: invalid model name",
        "this model does not support tools",
        "unauthorized",
    ],
)
def test_does_not_mistake_other_errors_for_an_overflow(text: str) -> None:
    assert is_context_overflow(text) is False


# -- the agent's reaction -----------------------------------------------------

def test_the_session_compacts_and_carries_on(project, settings, fake_ui) -> None:
    """An overflow ends the tool loop, not the session."""
    backend = OverflowingBackend(overflow_first=1)
    agent = make(project, settings, fake_ui, backend)

    agent.send("check the hardware")

    assert backend.calls == 2, "the request should be retried after compacting"
    assert backend.compacted == 1, "the history should have been summarised"
    assert any(kind == "warn" for kind, _ in fake_ui.log)


def test_repeated_overflows_end_the_session_with_a_clear_message(project, settings, fake_ui) -> None:
    """A few compactions are allowed; beyond that the session must not loop."""
    backend = OverflowingBackend(overflow_first=99)
    agent = make(project, settings, fake_ui, backend)

    agent.send("check the hardware")

    assert 2 <= backend.calls <= 5, "it should compact a few times, then give up"
    errors = [v for kind, v in fake_ui.log if kind == "error"]
    assert errors, "the user should be told why the session stopped"
    assert "context window" in str(errors[0])


def test_the_history_budget_follows_the_context_window(project, settings, fake_ui) -> None:
    """A small window must mean a short history budget."""
    backend = OverflowingBackend(overflow_first=0)
    agent = make(project, settings, fake_ui, backend)

    # The default budget for a low-capability model is 48k characters.
    default_budget = agent.capability.history_budget_chars
    assert agent.history_budget() < default_budget
    # ~8192 tokens minus the system prompt, in characters.
    assert agent.history_budget() < 8192 * 4


def test_without_a_known_window_the_budget_is_the_capability_default(project, settings, fake_ui) -> None:
    backend = OverflowingBackend(overflow_first=0)
    backend.context_budget_tokens = None
    agent = make(project, settings, fake_ui, backend)

    assert agent.history_budget() == agent.capability.history_budget_chars


def test_the_compaction_transcript_fits_the_window(project, settings, fake_ui) -> None:
    """The summarisation request must fit too, or the compaction fails as well."""
    backend = OverflowingBackend(overflow_first=0)
    agent = make(project, settings, fake_ui, backend)

    seen: list[str] = []

    def complete(system, prompt, *, max_tokens=8000, json_schema=None, images=None, **kwargs):
        seen.append(prompt)
        return "summary"

    backend.complete = complete  # type: ignore[method-assign]
    agent.history = [Message("user", ["x" * 5_000]) for _ in range(200)]
    agent.compact()

    assert seen, "the summariser should have been called"
    # 8192 tokens is about 32k characters; the prompt must stay well inside that.
    assert len(seen[0]) < 8192 * 4
