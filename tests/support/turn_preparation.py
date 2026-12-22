"""Prompt and history preparation helpers for test turns."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

from mindroom import ai as mindroom_ai
from mindroom.config.resolution import entity_model_name
from mindroom.execution_preparation import _build_unseen_context_messages
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.request_messages import TurnMessages
from mindroom.history.request_size import RequestFrame, request_sizer
from mindroom.history.runtime import (
    finalize_history_preparation,
    prepare_scope_history,
)
from mindroom.history.session_context import (
    ScopeSessionContext,
    load_scope_session,
)
from mindroom.history.types import (
    CompactionLifecycle,
    HistoryScope,
    PreparedHistoryState,
    ResolvedHistoryExecutionPlan,
    ResolvedHistorySettings,
)
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest
from tests.fakes.scripted_model import estimate_only_model

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
        Sequence,
    )
    from pathlib import Path

    from mindroom.agent_cli.turn import ContextDocument
    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.spec import AgentSpec
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.execution_preparation import PreparedExecutionContext
    from mindroom.llm.provider import ModelProvider
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.session_storage.store import (
        ConversationStore,
    )
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


class PreparedPrompt(NamedTuple):
    """The pieces of a fresh prompt tested before the run starts."""

    build: AgentBuild
    spec: AgentSpec
    execution: PreparedExecutionContext
    cli_context: Mapping[str, ContextDocument]
    memory_copy: Path | None


async def prepare_agent_and_prompt_for_test(
    ctx: ResponseTurnContext,
    *,
    prompt: str,
    runtime_paths: RuntimePaths,
    config: Config,
    scope_context: ScopeSessionContext | None = None,
    current_event_id: str | None = None,
    **turn_inputs: Any,  # noqa: ANN401
) -> PreparedPrompt:
    """Prepare one agent turn through ``ai._prepare_agent_and_prompt`` with a plain top-level turn's inputs.

    ``turn_inputs`` names the ``ResponseTurnContext`` fields a test sets beyond ``prompt``; every other one keeps
    ``ctx``'s value.
    """
    prepared = await mindroom_ai._prepare_agent_and_prompt(
        replace(ctx, prompt=prompt, **turn_inputs),
        runtime_paths=runtime_paths,
        config=config,
        scope_context=scope_context,
        current_event_id=current_event_id,
    )
    return PreparedPrompt(*prepared)


def build_unseen_context_messages_for_test(
    prompt: str,
    thread_history: Sequence[ResolvedVisibleMessage],
    **options: Any,  # noqa: ANN401
) -> tuple[TurnMessages, list[str]]:
    """Build one turn's unseen thread context through ``_build_unseen_context_messages`` with a plain reply's options.

    ``options`` names the options a test sets; the others take the values a thread reply without a sender, display
    names, timestamp, transient context, or attachments passes, in UTC.
    """
    turn_options: dict[str, Any] = {
        "transient_context_messages": (),
        "current_sender_id": None,
        "member_display_names": {},
        "current_timestamp_ms": None,
        "prompt_event_id": None,
        "current_prompt_is_structured": False,
        "timezone": "UTC",
        "attachment_context": None,
    }
    return _build_unseen_context_messages(prompt, thread_history, **(turn_options | options))


def request_frame(
    prompt: str = "Current prompt",
    *,
    system: str | None = None,
    turn: Message | None = None,
) -> RequestFrame:
    """Return the frame of a reply without settings or tools around the scope's history.

    Its system prompt is ``system``, none when None, and its turn is ``turn``, a user message of ``prompt`` when None.
    """
    return RequestFrame(
        ModelRequest(messages=()),
        () if system is None else (Message(role="system", content=system),),
        TurnMessages(prompt=turn or Message(role="user", content=prompt)),
    )


async def prepare_history_for_run_for_test(
    *,
    agent_name: str,
    full_prompt: str,
    session_id: str | None,
    runtime_paths: RuntimePaths,
    config: Config,
    execution_identity: ToolExecutionIdentity | None,
    model: ModelProvider | None = None,
    storage: ConversationStore | None = None,
    session: ConversationSession | None = None,
    history_settings: ResolvedHistorySettings | None = None,
    active_model_name: str | None = None,
    active_context_window: int | None = None,
    system_prompt: str | None = None,
    scope: HistoryScope | None = None,
    execution_plan: ResolvedHistoryExecutionPlan | None = None,
    compaction_lifecycle: CompactionLifecycle | None = None,
) -> PreparedHistoryState:
    """Compose the production history-preparation seams for one test run of an agent without tools.

    The run's first request holds ``system_prompt``, the scope's history, and ``full_prompt`` as its turn. ``model``
    is the provider the run's requests go to; without one, history is sized by estimate alone.
    """
    resolved_scope = scope or HistoryScope(kind="agent", scope_id=agent_name)
    model = model or estimate_only_model()
    model_name = active_model_name or entity_model_name(config, agent_name)
    resolved_inputs = resolve_history_preparation_inputs(
        config=config,
        history_settings=history_settings or config.resolve_scope(agent_name).history_settings,
        active_model_name=model_name,
        active_context_window=active_context_window,
    )
    if execution_plan is not None:
        resolved_inputs = replace(resolved_inputs, execution_plan=execution_plan)
    frame = request_frame(full_prompt, system=system_prompt)
    scope_history_kwargs = {
        "sizer": request_sizer(model, config, model_name),
        "frame": frame,
        "resolved_inputs": resolved_inputs,
        "runtime_paths": runtime_paths,
        "config": config,
        "compaction_lifecycle": compaction_lifecycle,
        "pipeline_timing": None,
        "allow_native_compaction": True,
    }
    if storage is not None and session_id is not None:
        persisted_session = session
        if persisted_session is None:
            persisted_session = storage.load_session(session_id)
        scope_context = ScopeSessionContext(
            scope=resolved_scope,
            storage=storage,
            session=persisted_session,
            session_id=session_id,
            storage_factory=lambda: storage,
        )
        prepared_scope_history = await prepare_scope_history(scope_context=scope_context, **scope_history_kwargs)
    else:
        scope_context = (
            load_scope_session(
                session_id=session_id,
                runtime_paths=runtime_paths,
                config=config,
                execution_identity=execution_identity,
                scope=resolved_scope,
            )
            if session_id is not None
            else None
        )
        prepared_scope_history = await prepare_scope_history(scope_context=scope_context, **scope_history_kwargs)
    return finalize_history_preparation(
        prepared_scope_history=prepared_scope_history,
        frame=frame,
        pipeline_timing=None,
    )
