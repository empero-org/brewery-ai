"""Recovery for a model that describes an action instead of performing it.

Small local models (a quantised GGUF on llama.cpp, a 7B on Ollama) often narrate
the tool call they mean to make - "I'll check the hardware now" - and then stop.
Brewery sees a reply with no tool call, so nothing happens: the user is told an
action is coming and no action arrives.

Two things fix it:

* the text-mode prompt says the tool block must come first (see
  ``backends/openai_backend.py``), which removes most of the cases;
* this module spots the remaining ones and produces the corrective turn that
  asks for the call itself.

The detector is deliberately narrow. A reply that merely contains a first-person
verb is not a failure - models legitimately answer in prose - so the pattern has
to be a promise to *act*, matched against the verbs the tools actually use.
"""

from __future__ import annotations

import re

#: Verbs that map to something the tools do. Prose verbs ("explain", "know",
#: "think", "suggest") are deliberately absent: a model saying "let me explain"
#: is answering, not failing to act.
ACTION_VERBS = (
    "check|checking|look up|looking up|fetch|fetching|run|running|list|listing|"
    "find|finding|search|searching|estimate|estimating|prepare|preparing|"
    "install|installing|connect|connecting|select|selecting|choose|choosing|"
    "inspect|inspecting|detect|detecting|verify|verifying|create|creating|"
    "build|building|train|training|start|starting|import|importing|"
    "generate|generating|review|reviewing|evaluate|evaluating|test|testing|"
    "package|packaging|upload|uploading|ask|asking|download|downloading|"
    "gather|gathering|measure|measuring|query|querying|retrieve|retrieving|"
    "browse|browsing|scan|scanning"
)

#: "I'll check", "I will check", "I'm going to check", "Let me check".
#: The gap may not cross a colon, a semicolon or a line break: those introduce
#: content rather than the promised verb ("Let me suggest a plan: start with SFT"
#: is a suggestion, not a promise to start anything).
_PROMISE_RE = re.compile(
    rf"\b(?:i'?ll|i will|i'?m going to|i am going to|let me|let'?s)\b[^.!?:;\n]{{0,40}}?\b(?:{ACTION_VERBS})\b",
    re.IGNORECASE,
)

#: The same, but for a reply that opens with the promise rather than containing it.
_OPENING_PROMISE_RE = re.compile(
    rf"^\s*(?:first,?\s+|now,?\s+|ok(?:ay)?,?\s+|alright,?\s+)?"
    rf"(?:i'?ll|i will|i'?m going to|let me)\b[^.!?:;\n]{{0,40}}?\b(?:{ACTION_VERBS})\b",
    re.IGNORECASE,
)


def describes_an_action(text: str) -> bool:
    """Does this reply promise an action instead of taking it?

    True for "I'll check the hardware now" and "Let me look up the models",
    False for an ordinary answer ("LoRA freezes most of the weights"), for a
    promise of something that is not a tool action ("let me know if you need
    anything"), and for a reply that already contains the call.
    """
    stripped = (text or "").strip()
    if not stripped:
        return False
    if "<tool_call>" in stripped:
        return False  # it did call a tool
    return bool(_OPENING_PROMISE_RE.search(stripped) or _PROMISE_RE.search(stripped))


def nudge_message(tool_names: list[str]) -> str:
    """The corrective turn: say what went wrong and show the exact format."""
    listing = ", ".join(tool_names) if tool_names else "(none available)"
    return (
        "You described the action instead of taking it, so nothing happened. Do it now: "
        "reply with exactly one tool call block and nothing else, for example:\n"
        '<tool_call>{"name": "<tool name>", "arguments": {}}</tool_call>\n'
        f"Tools available right now: {listing}."
    )
