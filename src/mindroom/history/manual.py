"""Manual history compaction request interface."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.history.policy import describe_compaction_unavailability, resolve_history_preparation_inputs
from mindroom.history.session_context import create_scope_session_storage, scope_session_database_path
from mindroom.history.storage import latest_summary_text, new_scope_session, set_force_compaction
from mindroom.history.summary_focus import focused_summary_budget, format_compaction_focus
from mindroom.history.summary_input import minimum_focused_input_tokens
from mindroom.history.types import COMPACTION_SUMMARY_MIN_INPUT_TOKENS
from mindroom.logging_config import get_logger
from mindroom.providers.registry import model_token_counter
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.token_counting.counts import count
from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.types import HistoryPreparationInputs, HistoryScope, ResolvedHistoryExecutionPlan
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_model import TurnBudget


logger = get_logger(__name__)
_FOCUS_BUDGET_ERROR = (
    "the summary model has too little input budget after adding the focus; shorten focus and try again"
)


async def scope_has_session(
    *,
    scope: HistoryScope,
    session_id: str,
    runtime_paths: RuntimePaths,
    config: Config,
    execution_identity: ToolExecutionIdentity | None,
) -> bool:
    """Return whether ``scope`` has a stored session ``session_id``, without loading its runs.

    A scope whose database file does not exist has none, and its store is never opened, which would create the file
    and, for a private agent, its owner record.
    """
    database = scope_session_database_path(
        scope=scope,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
    )
    if not database.is_file():
        return False
    return await run_session_storage_operation(
        partial(
            create_scope_session_storage,
            scope=scope,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
        ),
        lambda storage: storage.has_session(session_id),
    )


def _focus_fits_existing_summary(
    storage: ConversationStore,
    *,
    scope: HistoryScope,
    session_id: str,
    plan: ResolvedHistoryExecutionPlan,
    config: Config,
    runtime_paths: RuntimePaths,
    focus: str | None,
) -> str | None:
    """Return an error when ``focus`` leaves too little budget for the scope's stored handoff summary and a run."""
    if not focus:
        return None
    previous_summary = latest_summary_text(storage, session_id=session_id, scope=scope)
    if not previous_summary:
        return None
    assert plan.summary_input_budget_tokens is not None
    remaining = focused_summary_budget(plan.summary_input_budget_tokens, format_compaction_focus(focus))
    counter = model_token_counter(config, runtime_paths, plan.compaction_model_name)
    if remaining <= minimum_focused_input_tokens(previous_summary, partial(count, counter, upper_bound=True)):
        return _FOCUS_BUDGET_ERROR
    return None


async def validate_manual_compaction_request(
    *,
    scope: HistoryScope,
    session_id: str,
    runtime_paths: RuntimePaths,
    config: Config,
    execution_identity: ToolExecutionIdentity | None,
    active_model_name: str | None,
    room_id: str | None,
    thread_id: str | None = None,
    budget: TurnBudget | None = None,
    focus: str | None = None,
) -> str | None:
    """Validate a manual compaction request against both model budget and any stored handoff summary."""
    resolved = resolve_manual_compaction_plan(
        scope,
        config,
        runtime_paths,
        room_id,
        thread_id,
        budget,
        active_model_name,
        focus=focus,
    )
    if isinstance(resolved, str):
        return resolved
    if not focus:
        return None
    database = scope_session_database_path(
        scope=scope,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
    )
    if not database.is_file():
        return None
    _, inputs = resolved
    return await run_session_storage_operation(
        partial(
            create_scope_session_storage,
            scope=scope,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
        ),
        partial(
            _focus_fits_existing_summary,
            scope=scope,
            session_id=session_id,
            plan=inputs.execution_plan,
            config=config,
            runtime_paths=runtime_paths,
            focus=focus,
        ),
    )


async def schedule_compaction_before_next_reply(
    *,
    scope: HistoryScope,
    agent_name: str,
    session_id: str,
    runtime_paths: RuntimePaths,
    config: Config,
    execution_identity: ToolExecutionIdentity | None,
    active_model_name: str | None,
    room_id: str | None,
    thread_id: str | None = None,
    budget: TurnBudget | None = None,
    focus: str | None = None,
) -> str | None:
    """Schedule text compaction before the next reply in ``scope``; return why it is unavailable, else None.

    ``agent_name`` names the agent that asked (for logging); ``thread_id`` lets the thread's saved model choice
    decide the model when no ``active_model_name`` is given.
    """
    resolved = resolve_manual_compaction_plan(
        scope,
        config,
        runtime_paths,
        room_id,
        thread_id,
        budget,
        active_model_name,
        focus=focus,
    )
    if isinstance(resolved, str):
        return resolved
    _, inputs = resolved

    def queue_compaction(storage: ConversationStore) -> str | None:
        if (
            focus_error := _focus_fits_existing_summary(
                storage,
                scope=scope,
                session_id=session_id,
                plan=inputs.execution_plan,
                config=config,
                runtime_paths=runtime_paths,
                focus=focus,
            )
        ) is not None:
            return focus_error
        set_force_compaction(
            storage,
            session=new_scope_session(session_id=session_id, scope=scope),
            forced=True,
            focus=focus,
            intent_id=uuid4().hex,
        )
        return None

    # The request merges into the metadata the stored row holds, in the database's lane as the session's other writes
    # run; a new session names that row, which the write creates when the scope has none yet. No run save writes
    # session metadata, so the requesting run's own saves keep the request.
    unavailable = await run_session_storage_operation(
        partial(
            create_scope_session_storage,
            scope=scope,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
        ),
        queue_compaction,
    )
    if unavailable is not None:
        return unavailable
    logger.info(
        "Manual compaction scheduled",
        agent=agent_name,
        scope=scope.key,
    )
    return None


def resolve_manual_compaction_plan(
    scope: HistoryScope,
    config: Config,
    runtime_paths: RuntimePaths,
    room_id: str | None,
    thread_id: str | None,
    budget: TurnBudget | None,
    active_model_name: str | None = None,
    *,
    focus: str | None = None,
) -> tuple[str, HistoryPreparationInputs] | str:
    """Resolve the model and history policy without touching session storage."""
    # An agent scope's id is its agent; an ad-hoc team has no authored settings of its own.
    entity_name = scope.scope_id if scope.kind == "agent" else config.configured_team_name(scope.scope_id)
    model = resolve_turn_model(
        config,
        runtime_paths,
        ModelScope(entity=entity_name, room_id=room_id, thread_id=thread_id, explicit=active_model_name),
        budget,
    )
    inputs = resolve_history_preparation_inputs(
        config=config,
        history_settings=config.resolve_scope(entity_name).history_settings,
        active_model_name=model.model_name,
        active_context_window=model.context_window,
    )
    plan = inputs.execution_plan
    if unavailable := describe_compaction_unavailability(plan):
        return unavailable
    assert plan.summary_input_budget_tokens is not None
    remaining = focused_summary_budget(plan.summary_input_budget_tokens, format_compaction_focus(focus))
    if remaining < COMPACTION_SUMMARY_MIN_INPUT_TOKENS:
        return _FOCUS_BUDGET_ERROR
    return model.model_name, inputs
