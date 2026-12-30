"""Recovery for a model that describes an action instead of taking it.

Covers the detector (`agent/tool_nudge.py`) and the corrective turn the agent
loop sends when a reply promises an action but makes no tool call.
"""

from __future__ import annotations

import pytest

from brewery_ai.agent.tool_nudge import describes_an_action, nudge_message

# -- the detector -------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "I'll check this computer's hardware now.",
        "Let me look up the models for you.",
        "I'm going to run the training now.",
        "First, let me check the current project state.",
        "I'll now run the hardware check for this computer.",
        "I will fetch the dataset.",
        "Let me check whether you are logged in.",
    ],
)
def test_detects_a_promise_to_act(text: str) -> None:
    assert describes_an_action(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "LoRA freezes most of the weights and adds a small adapter.",
        "Let me know if you need anything else.",
        "I'll explain how LoRA works in simple terms.",
        "The learning rate controls how much the weights move.",
        "Sure! Here are three dataset ideas.",
        "I think the best model here is Qwen3-0.6B, because it is small.",
        "Let me suggest a plan: start with SFT on 500 examples.",
    ],
)
def test_ignores_an_ordinary_answer(text: str) -> None:
    assert describes_an_action(text) is False


def test_ignores_a_reply_that_already_called_a_tool() -> None:
    """The prose may promise an action, but the call is there - nothing to fix."""
    text = "I'll check the hardware now. <tool_call>{\"name\": \"detect_hardware\", \"arguments\": {}}</tool_call>"
    assert describes_an_action(text) is False


def test_detects_a_repeated_promise() -> None:
    """The observed failure repeated itself and ran into the token limit."""
    text = "I'll check this computer's hardware.I'll check this computer's hardware.Let me check the hardware on this machine."
    assert describes_an_action(text) is True


# -- the corrective turn ------------------------------------------------------

def test_nudge_message_names_the_tools_and_the_format() -> None:
    msg = nudge_message(["detect_hardware", "list_base_models"])
    assert "detect_hardware" in msg
    assert "list_base_models" in msg
    assert "<tool_call>" in msg
    assert "nothing happened" in msg


def test_nudge_message_copes_with_no_tools() -> None:
    msg = nudge_message([])
    assert "(none available)" in msg
    assert "<tool_call>" in msg
