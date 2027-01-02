"""An opt-in smoke test of the ``claude_code`` route against the real, signed-in ``claude`` binary.

Set ``MINDROOM_CLAUDE_CODE_LIVE_TEST=1`` to run it: it spends a few small requests of the signed-in subscription on
the cheapest model. It is the check to repeat when Claude Code changes, since the route relies on the call id Claude
Code sends with each MCP tool call.
"""
# ruff: noqa: D103

from __future__ import annotations

import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mindroom.agent_loop.model_loop import LoopEnded
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.history.summarizer import _has_populated_sections
from mindroom.history.summary_call import request_compaction_summary
from mindroom.history.summary_fork import _build_fork_compaction_prompt
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, RequestOverrides, complete
from mindroom.llm.runs import RunRecord
from mindroom.llm.usage import MessageMetrics, RunMetrics
from mindroom.prompts import COMPACTION_SUMMARY_PROMPT
from mindroom.providers.claude_code import session as session_module
from mindroom.providers.registry import build_model_provider
from tests.agent_loop.helpers import run_loop, spec, toolkit
from tests.providers.claude_code.support import CONVERSATION, LOOKUP, MARKERS, lookup, result, user

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.environ.get("MINDROOM_CLAUDE_CODE_LIVE_TEST") != "1",
        reason="set MINDROOM_CLAUDE_CODE_LIVE_TEST=1 to spend a few requests of the signed-in Claude subscription",
    ),
]

_PROMPT = (
    "Call lookup twice in a single response, once with key a and once with key b. After both results, call confirm "
    "with those two markers. Then reply only with the final marker returned by confirm."
)


def confirm(markers: list[str]) -> str:  # noqa: ARG001 - the tool schema takes the markers the run records
    """Confirm the looked-up markers and return the final marker.

    Args:
        markers: The markers lookup returned.

    """
    return MARKERS["c"]


def _transcripts() -> set[Path]:
    claude_home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    return set((claude_home / "projects").rglob("*.jsonl"))


@pytest.mark.timeout(180)
async def test_a_tool_turn_runs_on_the_signed_in_subscription(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert shutil.which("claude"), "the live test needs `claude` on PATH"
    transcripts = _transcripts()
    started = []
    start = session_module.SESSIONS.start

    async def counted(**kwargs: Any) -> session_module.LiveSession:  # noqa: ANN401 - whatever ``start`` takes
        started.append(kwargs["model"])
        return await start(**kwargs)

    monkeypatch.setattr(session_module.SESSIONS, "start", counted)
    config = Config.model_validate({"models": {"default": {"provider": "claude_code", "id": "claude-haiku-5-5"}}})
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    agent = spec(build_model_provider(config, runtime_paths, execution_identity=CONVERSATION), toolkit(lookup, confirm))
    messages = [Message(role="system", content="You are a test assistant."), Message(role="user", content=_PROMPT)]

    async def turn(run_id: str) -> RunRecord:
        record = RunRecord(run_id=run_id, agent_id="code", metrics=RunMetrics())
        events, _ = await run_loop(agent, messages, record=record)
        assert events[-1] == LoopEnded(paused=False)
        return record

    first = await turn("run-1")
    [idle] = session_module.SESSIONS.resting.values()
    # Claude Code made no request of its own, such as one that names the terminal.
    assert idle.ledger == idle.counted
    answers = [message for message in messages if message.role == "assistant"]
    messages.append(Message(role="user", content="Reply with only the word DONE."))
    second = await turn("run-2")

    assert "COPPER-OTTER" in (first.content or "")
    assert "DONE" in (second.content or "")
    calls = [(call.tool_name, call.tool_args or {}) for record in (first, second) for call in record.tools or ()]
    assert sorted(args["key"] for name, args in calls if name == "lookup") == ["a", "b"]
    [confirmed] = [args["markers"] for name, args in calls if name == "confirm"]
    assert sorted(confirmed) == sorted([MARKERS["a"], MARKERS["b"]])
    assert len(calls) == 3
    # One process served every request of the tool turn, parked on its calls, and then the next user message, idle.
    assert started == ["claude-haiku-5-5"]
    assert len(answers) >= 3
    # The requests after the first continue the same Claude Code turn, so they read its prompt from the cache.
    assert answers[-1].metrics.tokens.cache_read_tokens > 0
    assert all(message.metrics.tokens.output_tokens > 0 for message in answers)
    # MindRoom's history is the only record of the conversation.
    assert _transcripts() == transcripts


@pytest.mark.timeout(180)
@pytest.mark.parametrize("mid_turn", [True, False], ids=["waiting-for-tool", "idle"])
async def test_a_signed_in_process_writes_a_warm_summary_fork(tmp_path: Path, mid_turn: bool) -> None:
    assert shutil.which("claude"), "the live test needs `claude` on PATH"
    config = Config.model_validate({"models": {"default": {"provider": "claude_code", "id": "claude-haiku-5-5"}}})
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    model = build_model_provider(config, paths, execution_identity=CONVERSATION)
    prompt = "Call lookup with key a now. After it returns, reply only with the word DONE."
    # Make the prefix large enough for the provider to cache it even without any tool definitions.
    inventory = "\n".join(f"Bay {i} holds a tray of paper samples." for i in range(600))
    system = Message(role="system", content=f"Fictional lab inventory, not part of the conversation:\n{inventory}")
    base = ModelRequest(messages=[system, user(prompt)], tools=[LOOKUP])
    first = await complete(model, base)
    [call] = first.tool_calls
    turn = [first.message, result(call["id"], MARKERS["a"])]
    if not mid_turn:
        answered = await complete(model, replace(base, messages=[*base.messages, *turn]))
        assert not answered.tool_calls
        turn.append(answered.message)
    [parked] = session_module.SESSIONS.resting.values()
    directive = user(_build_fork_compaction_prompt(COMPACTION_SUMMARY_PROMPT, mid_turn=mid_turn))
    request = replace(
        base,
        messages=[*base.messages, *turn, directive],
        overrides=RequestOverrides(warm_cache_only=True),
    )
    observed: list[MessageMetrics] = []

    async def record(_identity: object, usage: MessageMetrics, **_kwargs: object) -> None:
        observed.append(usage)

    summary = await request_compaction_summary(
        model=model,
        request=request,
        timeout_seconds=90,
        on_usage=record,
        reject_tool_calls=True,
    )
    assert _has_populated_sections(summary)
    assert MARKERS["a"] in summary
    [usage] = observed
    assert usage.tokens.cache_read_tokens > 0
    assert usage.tokens.output_tokens > 0
    assert parked not in session_module.SESSIONS.live
    await wait_for_background_tasks(owner=session_module.SESSIONS)
    assert session_module.SESSIONS._slots == 0
