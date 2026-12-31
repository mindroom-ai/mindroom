"""Prompt and history preparation helpers for test turns."""

from collections.abc import (
    Sequence,
)
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from mindroom import ai as mindroom_ai
from mindroom.config.main import Config
from mindroom.config.resolution import entity_model_name
from mindroom.constants import RuntimePaths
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
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.prompt_message_tags import render_current_prompt
from mindroom.response_turn import ResponseTurnContext
from tests.fakes.scripted_model import estimate_only_model

if TYPE_CHECKING:
    from mindroom.llm.provider import ModelProvider
    from mindroom.session_storage.store import (
        ConversationStore,
    )
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


async def prepare_agent_and_prompt_for_test(
    ctx: ResponseTurnContext,
    *,
    prompt: str,
    runtime_paths: RuntimePaths,
    config: Config,
    scope_context: ScopeSessionContext | None = None,
    **turn_inputs: Any,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    """Prepare one agent turn through ``ai._prepare_agent_and_prompt`` with a plain top-level turn's inputs.

    ``turn_inputs`` names the ``ResponseTurnContext`` fields a test sets beyond ``prompt``; every other one keeps
    ``ctx``'s value.
    """
    return await mindroom_ai._prepare_agent_and_prompt(
        replace(ctx, prompt=prompt, **turn_inputs),
        runtime_paths=runtime_paths,
        config=config,
        scope_context=scope_context,
    )


def build_unseen_context_messages_for_test(
    prompt: str,
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    current_sender_id: str | None = None,
    prompt_event_id: str | None = None,
    current_prompt_is_structured: bool = False,
    config: Config,
    **options: Any,  # noqa: ANN401
) -> "tuple[TurnMessages, list[str]]":
    """Build a plain turn with the unseen messages before its current Matrix event."""
    turn = TurnMessages(
        prompt=Message(
            role="user",
            content=render_current_prompt(
                prompt,
                requester_id=current_sender_id,
                event_id=prompt_event_id,
                structured=current_prompt_is_structured,
                member_display_names={},
                intro=config.get_prompt("CURRENT_MESSAGE_PROMPT_INTRO"),
            ),
        ),
    )
    return _build_unseen_context_messages(
        turn,
        thread_history,
        config=config,
        **({"member_display_names": {}, "attachment_context": None} | options),
    )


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
    execution_identity: "ToolExecutionIdentity | None",
    model: "ModelProvider | None" = None,
    storage: "ConversationStore | None" = None,
    session: "ConversationSession | None" = None,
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
