"""Agent-controlled context compaction tool."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.config.main import Config  # noqa: TC001
from mindroom.constants import RuntimePaths  # noqa: TC001
from mindroom.history.manual import resolve_manual_compaction_plan, schedule_compaction_before_next_reply
from mindroom.history.types import HistoryScope
from mindroom.logging_config import get_logger
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.invocation import current_tool_call
from mindroom.tool_system.runtime_context import get_tool_runtime_context

if TYPE_CHECKING:
    from mindroom.history.types import HistoryPreparationInputs
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


def _compaction_execution_fingerprint(config: Config, inputs: HistoryPreparationInputs) -> tuple[object, ...]:
    """Return the compaction policy, summary model definitions, and prompt that execution depends on."""
    plan = inputs.execution_plan
    primary_model = config.models.get(plan.compaction_model_name)
    fallback_model = (
        config.models.get(plan.compaction_fallback_model_name)
        if plan.compaction_fallback_model_name is not None
        else None
    )
    return (
        inputs,
        primary_model.model_dump() if primary_model is not None else None,
        fallback_model.model_dump() if fallback_model is not None else None,
        config.get_prompt("COMPACTION_SUMMARY_PROMPT"),
    )


logger = get_logger(__name__)
_MAX_FOCUS_CHARS = 1_000


class CompactContextTools(Toolkit):
    """Tool that triggers scoped mid-turn context compaction."""

    offer_output_path = False

    def __init__(
        self,
        agent_name: str,
        config: Config,
        runtime_paths: RuntimePaths,
        execution_identity: ToolExecutionIdentity | None,
    ) -> None:
        self._agent_name = agent_name
        self._config = config
        self._runtime_paths = runtime_paths
        self._execution_identity = execution_identity
        super().__init__(name="compact_context", tools=[self.compact_context])

    async def compact_context(self, focus: str | None = None) -> str:
        """Compact context before the next model request.

        Args:
            focus: What to preserve or omit in the summary (up to 1,000 characters).

        """
        if focus is not None:
            if not isinstance(focus, str) or len(focus.strip()) > _MAX_FOCUS_CHARS:
                msg = f"focus must be a string of at most {_MAX_FOCUS_CHARS:,} characters."
                raise ValueError(msg)
            focus = focus.strip() or None
        runtime_context = get_tool_runtime_context()
        # The scope the running entity stores to: a team member's is its team's, an agent's own is its own.
        call = current_tool_call()
        scope = (
            call.context.history_scope
            if call is not None and call.context.history_scope is not None
            else HistoryScope(kind="agent", scope_id=self._agent_name)
        )
        # The session the toolkit was built for, else the running conversation's.
        built_session_id = self._execution_identity.session_id if self._execution_identity is not None else None
        session_id = built_session_id or (runtime_context.session_id if runtime_context is not None else None)
        if session_id is None:
            return "Error: No active session available. Cannot determine session."
        # A team member's call carries the leader's model on call.context.model_name while runtime_context is rebound
        # to the member's own model, so prefer call.context.model_name for the scope being compacted.
        active_model_name = (
            call.context.model_name
            if call is not None and call.context.model_name is not None
            else (runtime_context.active_model_name if runtime_context is not None else None)
        )
        room_id = runtime_context.room_id if runtime_context is not None else None
        thread_id = runtime_context.resolved_thread_id if runtime_context is not None else None

        live_config = (
            runtime_context.current_config
            if runtime_context is not None and runtime_context.config_provider is not None
            else self._config
        )
        compaction_requests = call.context.compaction_requests if call is not None else None
        if compaction_requests is not None:
            # Mid-turn compaction runs in the enclosing loop's hook, whose policy and summarizer config were captured
            # from self._config at run start. Admit immediate mid-turn compaction only when self._config can execute it
            # and live_config still resolves the exact same compaction policy, summary models, and summary prompt.
            plan = resolve_manual_compaction_plan(
                scope,
                self._config,
                self._runtime_paths,
                room_id,
                thread_id,
                None,
                active_model_name,
                focus=focus,
            )
            if isinstance(plan, str):
                if live_config is self._config:
                    return f"Error: Compaction is unavailable for this scope because {plan}."
            elif live_config is self._config or self._live_compaction_matches_active(
                live_config=live_config,
                active_inputs=plan[1],
                scope=scope,
                room_id=room_id,
                thread_id=thread_id,
                active_model_name=active_model_name,
                focus=focus,
            ):
                compaction_requests[scope] = focus
                logger.info("Mid-turn compaction requested", agent=self._agent_name, scope=scope.key)
                return "Compaction will run now before the next model request in this scope."

        next_reply_model = (
            None
            if live_config is not self._config
            and active_model_name is not None
            and active_model_name not in live_config.models
            else active_model_name
        )
        unavailable = await schedule_compaction_before_next_reply(
            scope=scope,
            agent_name=self._agent_name,
            session_id=session_id,
            runtime_paths=self._runtime_paths,
            config=live_config,
            execution_identity=self._execution_identity,
            active_model_name=next_reply_model,
            room_id=room_id,
            thread_id=thread_id,
            focus=focus,
        )
        if unavailable is not None:
            return f"Error: Compaction is unavailable for this scope because {unavailable}."
        return "Compaction will run before the next reply in this conversation scope."

    def _live_compaction_matches_active(
        self,
        *,
        live_config: Config,
        active_inputs: HistoryPreparationInputs,
        scope: HistoryScope,
        room_id: str | None,
        thread_id: str | None,
        active_model_name: str | None,
        focus: str | None,
    ) -> bool:
        live_plan = resolve_manual_compaction_plan(
            scope,
            live_config,
            self._runtime_paths,
            room_id,
            thread_id,
            None,
            active_model_name,
            focus=focus,
        )
        if isinstance(live_plan, str):
            return False
        return _compaction_execution_fingerprint(self._config, active_inputs) == _compaction_execution_fingerprint(
            live_config,
            live_plan[1],
        )
