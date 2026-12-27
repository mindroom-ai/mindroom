"""Offline Matrix approvals cannot carry an Ultra turn onto a different route or login."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.config.main import Config
from mindroom.llm.errors import AuthenticationFailed
from mindroom.llm.provider import ModelIdentity
from mindroom.providers import registry
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from tests.delegation_helpers import approval_calls_for, approval_executor, registered_report_tool, respond, resume
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.identity_helpers import entity_ids
from tests.providers.test_gemini_ultra_journey import _IDENTITY, _finished, _step
from tests.providers.test_gemini_ultra_journey import journey as journey  # noqa: PLC0414 - pytest fixture
from tests.providers.test_gemini_ultra_journey import offline as offline  # noqa: PLC0414 - pytest fixture

if TYPE_CHECKING:
    from tests.providers.test_gemini_ultra_journey import _Journey


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, "login", "paid"])
async def test_matrix_approval_is_pinned_to_the_ultra_route_and_login(
    offline: _Journey,
    monkeypatch: pytest.MonkeyPatch,
    change: str | None,
) -> None:
    """Resume the persisted tool call only with its original model and login, including its result in replay."""
    paths = offline.paths
    config = Config.model_validate(
        {
            "models": offline.config.models,
            "agents": {"test": {"display_name": "Test", "model": "default", "tools": ["report"]}},
            "administrators": offline.config.administrators,
            "defaults": {"tools": []},
            "memory": {"backend": "none"},
            "background_tool_jobs": {"enabled": False},
            "tool_approval": {"rules": [{"match": "write_report", "action": "require_approval"}]},
        },
    )
    identity = replace(
        _IDENTITY,
        channel="matrix",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session",
    )
    entity_ids(config, paths)
    offline.login()
    offline.response_frames = [
        *_step(0, "function_call", name="write_report", id="report_call", arguments={}),
        _finished("requires_action"),
    ]

    with registered_report_tool() as report:
        paused = await respond("test", "Write a report", config=config, runtime_paths=paths, identity=identity)
        assert isinstance(paused, PausedAttempt)
        approvals = approval_calls_for(paused, default_agent="test", toolkit_names={"write_report": "report"})
        assert len(offline.bodies) == 1
        assert report.written == []

        paid = ScriptedModel([answer("Paid response")], identity=ModelIdentity(provider="Google", id="gemini-4-neon"))
        if change == "paid":
            config = config.model_copy(update={"models": config.models | {"default": config.models["paid"]}})
            monkeypatch.setattr(registry, "_build_adapter", lambda *_args, **_kwargs: paid)
        elif change == "login":
            assert offline.cli("logout").exit_code == 0
            offline.login()
        offline.response_frames = [*_step(0, "model_output", {"type": "text", "text": "Report done."}), _finished()]

        async def resume_report() -> CompletedApprovalRun | PausedAttempt:
            return await resume(
                approval_executor(config, paths),
                paused,
                approvals,
                agent_name="test",
                config=config,
                runtime_paths=paths,
                identity=identity,
                decisions={"report_call": True},
            )

        if change:
            with pytest.raises(AuthenticationFailed, match="start a new turn"):
                await resume_report()
            assert report.written == []
            assert not paid.requests
            assert len(offline.bodies) == 1
        else:
            result = await resume_report()
            assert isinstance(result, CompletedApprovalRun)
            assert report.written == ["written"]
            assert len(offline.bodies) == 2
            assert any(step.get("call_id") == "report_call" for step in offline.bodies[-1]["input"])
