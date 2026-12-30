"""P7.3: regression tests that the eval/loop tools added in P1-P3 keep the agent loop's
prompt-cache and append-only-history invariants intact.

The loop sends *every* tool on every call for capable backends (`tool_specs()` -> `specs()`,
"always the same list: keeps the prompt cache and thinking valid") and enforces level gates at
execution. These tests assert the new tools neither change the tool list mid-session nor the
system prompt, that history stays append-only with every call answered, and that the gated
`run_brew_loop` is enforced at execution time.
"""

from __future__ import annotations

from test_agent_loop import call, make_agent, say

from brewery_ai.agent.tools.base import REGISTRY

NEW_TOOLS = (
    "run_eval",
    "judge_eval",
    "classify_failures",
    "generate_fixup_data",
    "propose_next_stage",
    "save_eval_suite",
    "list_eval_suites",
    "run_brew_loop",
)


def _assert_history_consistent(agent):
    # append-only: every assistant tool call is answered by its tool result(s), in order
    for i, m in enumerate(agent.history):
        if m.role == "assistant" and m.tool_calls:
            answered = [r.tool_call_id for r in agent.history[i + 1 : i + 1 + len(m.tool_calls)]]
            assert answered == [c.id for c in m.tool_calls]


def test_new_tools_are_offered_and_history_stays_valid(project, fake_ui):
    agent, backend = make_agent(
        project,
        fake_ui,
        [
            call(("list_eval_suites", {})),
            say("Here are your eval suites."),
        ],
    )
    agent.send("show my eval suites")

    sent = set(backend.calls[0]["tools"])
    for t in NEW_TOOLS:
        assert t in sent, f"{t} was not offered to the backend"

    # the tool list is identical on every call and equals the whole registry (prompt-cache safe)
    assert all(len(c["tools"]) == len(REGISTRY) for c in backend.calls)
    # the system prompt never changes mid-session
    assert len({c["system"] for c in backend.calls}) == 1
    _assert_history_consistent(agent)
    # a successful new tool appends a non-error tool message
    tool_msgs = [m for m in agent.history if m.role == "tool"]
    assert tool_msgs and not tool_msgs[0].is_error


def test_run_brew_loop_gated_at_execution_for_beginner(project, fake_ui):
    project.state.level = "beginner"
    project.save()
    agent, backend = make_agent(
        project,
        fake_ui,
        [
            call(("run_brew_loop", {"suite_name": "s"})),
            say("ok"),
        ],
    )
    agent.send("run the brew loop")

    # capable backends are still offered every tool; the level gate fires when it runs
    assert "run_brew_loop" in set(backend.calls[0]["tools"])
    tool_msgs = [m for m in agent.history if m.role == "tool"]
    assert tool_msgs and tool_msgs[0].is_error and "only available at these levels" in tool_msgs[0].parts[0]
    _assert_history_consistent(agent)
    assert agent.history[-1].role == "assistant"  # the session recovered and finished