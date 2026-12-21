"""Shared setup for provider-facing workflow fork tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest_asyncio

from mindroom.config.models import ModelConfig
from tests.fakes.scripted_model import tool_call
from tests.workflow_helpers import workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Any

    import pytest

    from mindroom.llm.provider import ModelRequest
    from tests.workflow_helpers import WorkflowStack


def ask(session: str, turn: int, message: str) -> dict[str, object]:
    """Build the wire arguments of one session turn."""
    return {"session": session, "turn": turn, "message": message}


def fork(session: str, turn: int, name: str) -> dict[str, object]:
    """Build the wire arguments for a session fork."""
    return {"fork": session, "turn": turn, "name": name}


def assert_tool_history(
    request: ModelRequest,
    original_call: dict[str, Any],
    sentinel: str,
    latest: str,
    *absent: str,
) -> None:
    """Check that a branch sees one original typed tool exchange and only its own follow-up."""
    messages = request.messages
    replayed_calls = [call for message in messages for call in message.tool_calls or ()]
    assert replayed_calls == [original_call]
    results = [message for message in messages if message.role == "tool"]
    assert [(message.tool_call_id, message.content) for message in results] == [("original-call", sentinel)]
    text = "\n".join(str(message.content) for message in messages if message.role in ("user", "assistant"))
    assert all(wanted in text for wanted in ("Investigate", "Done investigating", latest))
    assert "Earlier conversation:" not in text
    assert not any(value in text for value in absent)


def configure_model_switch(stack: WorkflowStack) -> dict[str, Any]:
    """Offer an alternate model through the real thread-model tool."""
    config = stack.context.config
    caller = config.agents[stack.context.agent_name]
    caller.tools = [*caller.tools, "thread_model"]
    caller.allowed_subagent_models = ["default", "alternate"]
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    return tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")


@pytest_asyncio.fixture
async def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """Start the workflow owner with real stores, jobs, and delegation."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        try:
            yield stack
        finally:
            await stack.close()
