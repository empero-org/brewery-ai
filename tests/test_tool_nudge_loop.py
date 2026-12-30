"""The agent loop's corrective turn for a model that describes instead of acting.

A small local model often says "I'll check the hardware now" and stops. The
agent must notice, ask for the call, and run it - rather than handing the user
back an empty promise.
"""

from __future__ import annotations

import pytest

from brewery_ai.agent.loop import Agent
from brewery_ai.backends.base import Backend, Message, Turn
from brewery_ai.jobs.manager import JobManager
from brewery_ai.settings import BackendSettings, Settings


class ScriptedBackend(Backend):
    """Returns the given replies in order, then stops calling tools.

    Like the real [OI]-compatible backend in text mode, a ``<tool_call>`` block
    in the reply is parsed into a real tool call.
    """

    capability = "low"
    provider = "stub"

    def __init__(self, replies: list[str]) -> None:
        self.model = "stub"
        self.replies = list(replies)
        self.seen: list[list[Message]] = []

    @property
    def label(self) -> str:
        return "stub:stub"

    def chat(self, system, messages, tools, *, on_text=None, on_progress=None) -> Turn:
        from brewery_ai.backends.openai_backend import _calls_from_text

        self.seen.append(list(messages))
        text = self.replies.pop(0) if self.replies else "All done."
        if on_text:
            on_text(text)
        calls, body = _calls_from_text(text)
        return Turn(message=Message("assistant", [body.strip()] if body.strip() else [], calls), stop_reason="tool_use" if calls else "end")

    def complete(self, system, prompt, *, max_tokens=8000, json_schema=None, images=None, **kwargs) -> str:
        return ""


@pytest.fixture
def settings() -> Settings:
    s = Settings()
    s.backend = BackendSettings(preset="custom", provider="openai", model="stub", capability="low")
    return s


def make_agent(project, settings, ui, replies: list[str]) -> Agent:
    return Agent(project, settings, ScriptedBackend(replies), ui, JobManager(project))


def test_a_promise_triggers_one_corrective_turn(project, settings, fake_ui) -> None:
    """The model says it will act, does not, and is asked to actually act."""
    project.state.phase = "compute"
    project.save()
    backend = ScriptedBackend(["I'll check this computer's hardware now."])
    agent = Agent(project, settings, backend, fake_ui, JobManager(project))

    agent.send("Check what GPUs this computer has.")

    # The corrective turn was sent as a user message naming the format.
    nudges = [m for m in agent.history if m.role == "user" and "nothing happened" in m.text]
    assert nudges, "the agent should ask for the tool call"
    assert "<tool_call>" in nudges[0].text
    assert "detect_hardware" in nudges[0].text


def test_the_corrective_turn_happens_only_once(project, settings, fake_ui) -> None:
    """A model that ignores the nudge must not be nudged forever."""
    backend = ScriptedBackend(["I'll check the hardware now."] * 5)
    agent = Agent(project, settings, backend, fake_ui, JobManager(project))

    agent.send("Check what GPUs this computer has.")

    nudges = [m for m in agent.history if m.role == "user" and "nothing happened" in m.text]
    assert len(nudges) == 1, f"expected exactly one corrective turn, got {len(nudges)}"


def test_an_ordinary_answer_is_not_nudged(project, settings, fake_ui) -> None:
    """A model that answers in prose has done its job - do not interrupt it."""
    backend = ScriptedBackend(["LoRA freezes most of the weights and adds a small adapter."])
    agent = Agent(project, settings, backend, fake_ui, JobManager(project))

    agent.send("What is LoRA?")

    nudges = [m for m in agent.history if m.role == "user" and "nothing happened" in m.text]
    assert not nudges, "a normal answer must not be nudged"


def test_a_reply_that_called_a_tool_is_not_nudged(project, settings, fake_ui) -> None:
    backend = ScriptedBackend(
        ['<tool_call>{"name": "detect_hardware", "arguments": {}}</tool_call>']
    )
    agent = Agent(project, settings, backend, fake_ui, JobManager(project))

    agent.send("Check what GPUs this computer has.")

    nudges = [m for m in agent.history if m.role == "user" and "nothing happened" in m.text]
    assert not nudges


def test_the_nudge_is_answered_by_a_tool_call(project, settings, fake_ui) -> None:
    """After the nudge the model emits a call, and the tool actually runs."""
    project.state.phase = "compute"
    project.save()
    backend = ScriptedBackend(
        [
            "I'll check this computer's hardware now.",
            '<tool_call>{"name": "detect_hardware", "arguments": {}}</tool_call>',
        ]
    )
    agent = Agent(project, settings, backend, fake_ui, JobManager(project))

    agent.send("Check what GPUs this computer has.")

    # The tool ran: a tool-role message is in the history.
    tool_messages = [m for m in agent.history if m.role == "tool"]
    assert tool_messages, "the tool should have run after the nudge"
    assert tool_messages[0].name == "detect_hardware"


def test_the_text_mode_prompt_says_the_block_comes_first() -> None:
    """The prompt fix is the root cause fix; keep it in place."""
    from brewery_ai.backends.openai_backend import TEXT_TOOLS_PROMPT

    assert "FIRST thing in your reply" in TEXT_TOOLS_PROMPT
    assert "overrides the" in TEXT_TOOLS_PROMPT
