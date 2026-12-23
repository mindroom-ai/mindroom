"""Continue a low-level loop fixture without rebuilding its synthetic agent."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from mindroom.approval.resume import ResumeDecisions, resume_from_session
from mindroom.history.native import restore_native_history, with_native_history
from mindroom.history.replay import configured_replay_plan
from mindroom.loop_hooks import HookTurn, agent_loop_hooks, offered_tool_output_version
from mindroom.run_storage import persist_into

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.model_loop import LoopHooks
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.types import ResolvedReplayPlan
    from mindroom.llm.events import RunEvent
    from mindroom.llm.runs import RunRecord
    from mindroom.run_storage import RunStorage
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


@dataclass(frozen=True, kw_only=True)
class SessionContinuation:
    """Drive a saved fixture with the real loop, replay plan and hooks, but no response envelope."""

    build: AgentBuild
    config: Config
    runtime_paths: RuntimePaths
    model_name: str
    storage: RunStorage
    user_id: str | None
    execution_identity: ToolExecutionIdentity | None = None

    @cached_property
    def _plan(self) -> ResolvedReplayPlan:
        return configured_replay_plan(
            history_settings=self.build.history_settings,
            estimated_tokens=0,
            add_history_to_context=True,
        )

    @cached_property
    def _hooks(self) -> LoopHooks:
        return agent_loop_hooks(
            self.build,
            HookTurn(
                config=self.config,
                runtime_paths=self.runtime_paths,
                model_name=self.model_name,
                storage=self.storage,
                replay_plan=self._plan,
                prompt_id=None,
                execution_identity=self.execution_identity,
                pruned_tool_output_version=offered_tool_output_version(self.build.spec),
            ),
            steering=False,
        )

    def events(self, paused: RunRecord, decisions: ResumeDecisions) -> AsyncIterator[RunEvent]:
        """Resume from the session, not the mutable state of the fixture's original loop."""
        build, storage = self.build, self.storage
        native = restore_native_history(
            build.spec.model,
            persisted_run=paused,
            session=storage.session if storage.scope is not None else None,
            replay_plan=self._plan,
            history_settings=build.history_settings,
        )
        return resume_from_session(
            build.spec,
            paused,
            decisions,
            storage=storage,
            settings=build.history_settings,
            plan=self._plan,
            user_id=self.user_id,
            hooks=self._hooks,
            persist=persist_into(None, storage),
            request_template=with_native_history(build.request_template, native),
            model_name=self.model_name,
        )
