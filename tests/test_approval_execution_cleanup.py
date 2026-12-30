"""A team approval resume finalizes consumption when assembly fails."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.history.session_context import ScopeSessionContext
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunStatus, TeamRunRecord
from mindroom.session_storage.types import ConversationSession
from mindroom.teams.resume import continue_paused_team_run
from mindroom.teams.spec import TeamMode
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


def _identity() -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )


def _config() -> Config:
    return Config(agents={"general": AgentConfig(display_name="General", rooms=[])})


@pytest.mark.asyncio
async def test_team_approval_finalizes_consumption_after_member_assembly_fails(tmp_path: Path) -> None:
    """A team resume whose members cannot be assembled still finalizes consumption, and that failure surfaces."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    identity = _identity()
    scope = ScopeSessionContext(
        scope=HistoryScope(kind="team", scope_id="research"),
        storage=MagicMock(),
        session=ConversationSession(
            session_id="session-1",
            kind="team",
            owner_id="research",
            runs=[TeamRunRecord(run_id="run-1", session_id="session-1", status=RunStatus.paused, team_id=None)],
        ),
        session_id="session-1",
        storage_factory=lambda: MagicMock(),
    )
    finalized: list[bool] = []

    async def fail_finalization() -> None:
        finalized.append(True)
        msg = "consumption finalization failed"
        raise RuntimeError(msg)

    with (
        patch("mindroom.teams.resume.load_scope_session", return_value=scope),
        patch("mindroom.teams.resume.resolve_exact_team_members", side_effect=RuntimeError("assembly failed")),
        patch("mindroom.teams.resume.finalize_consumption", new=fail_finalization),
        pytest.raises(RuntimeError, match="consumption finalization failed"),
    ):
        await continue_paused_team_run(
            member_names=("general",),
            mode=TeamMode.COORDINATE,
            config=config,
            runtime_paths=paths,
            execution_identity=identity,
            session_id="session-1",
            run_id="run-1",
            user_id=identity.requester_id,
            configured_team_name="research",
            model_name="default",
            refresh_scheduler=None,
            history_scope=scope.scope,
            progress=None,
            member_model_names=None,
            approval_calls=(),
            prior_tool_trace=(),
            prior_presentation_state=None,
            show_tool_calls=True,
            system_enrichment_items=(),
            quiet=False,
        )

    assert finalized == [True]
