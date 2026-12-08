"""Adapt a claimed hidden call to native execution and the ordinary response driver."""

from __future__ import annotations

from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom.agent_cli.delegation import advance_cli_delegation
from mindroom.agent_cli.events import stream_cli_events
from mindroom.agent_cli.lifetime import response_cli_lifetime
from mindroom.agent_cli.minimal_agent import bind_minimal_owner, minimal_context_documents, prepare_minimal_catalog
from mindroom.agent_cli.projection import register_cli_media
from mindroom.agent_cli.session import CONFIG_RELOAD_CALL, reload_stop_text
from mindroom.agent_loop.build import tool_owners_by_agent
from mindroom.agent_loop.spec import RunContext
from mindroom.approval.tool_owners import validate_approval_tool_owners
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.history.interrupted_replay import (
    build_interrupted_replay_snapshot,
    persist_interrupted_replay_snapshot,
    split_interrupted_tool_trace,
    stored_turn_input,
)
from mindroom.history.run_checkpoint import wake_was_folded
from mindroom.history.tool_output_lookup import bind_tool_output_reader
from mindroom.history.types import owner_scope
from mindroom.hooks.types import EnrichmentItem
from mindroom.llm.events import ToolCallOrigin, ToolCompleted, ToolStarted
from mindroom.llm.message_meta import EMPTY_META, MessageMeta
from mindroom.media_inputs import MediaInputs
from mindroom.owner_run_options import owner_run_metadata, restore_owner_run
from mindroom.response_turn import (
    CompletedApprovalRun,
    PausedAnswer,
    PausedAttempt,
    ResponsePausedForApproval,
    ResponseTurnContext,
    apply_exact_approval_decisions,
)
from mindroom.session_storage.store import write_with_session_state
from mindroom.tool_system.agent_tool_calls import AgentToolCallMedia, AgentToolCallStep, execute_agent_tool_call
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.events import CollectedStreamPresentation
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.toolkit_run_state import InitialToolkitState, delete_toolkit_run_state, load_toolkit_run_state
from mindroom.turn_continuation import continuation_decision_from_tools
from mindroom.turn_origin import TurnIntent
from mindroom.turn_restrictions import NO_TOOLS_DENIAL_MESSAGE, restamp_derived_turn_restrictions

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.agent_cli.approval import CliApprovalCall
    from mindroom.agent_cli.turn import LiveTurnTools
    from mindroom.agent_loop.build import AgentBuild
    from mindroom.delegation.state import ChildResponseRunner
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.llm.events import ReportedCall
    from mindroom.llm.runs import RunRecord
    from mindroom.run_storage import RunStorage
    from mindroom.streaming import ProgressPublisher
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolBinding, PreparedAgentToolCatalog
    from mindroom.tool_system.events import ToolTraceEntry
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolValue

__all__ = ["CliFollowUpTurn", "continue_cli_approval"]


@dataclass(frozen=True)
class CliFollowUpTurn:
    """The fresh minimal turn that reports a recovered hidden call's decision or result."""

    ctx: ResponseTurnContext
    presentation: CollectedStreamPresentation
    initial_continuation_count: int


async def continue_cli_approval(  # noqa: C901, PLR0912, PLR0915 - one claimed recovery attempt
    build: AgentBuild,
    continuation: ApprovalContinuation,
    payload: CliApprovalCall,
    persisted: RunRecord,
    storage: RunStorage,
    *,
    paused_answer: PausedAnswer,
    runtime_context: ToolRuntimeContext,
    tool_trace_collector: list[ToolTraceEntry],
    authorize: Callable[[PreparedAgentToolBinding], Awaitable[None]],
    progress: ProgressPublisher | None,
    run_child: ChildResponseRunner | None = None,
    turn: ResponseTurnContext | None = None,
) -> CompletedApprovalRun | PausedAttempt | CliFollowUpTurn:
    """Execute the exact approved hidden call; the old Bash process never resumes.

    The fresh model turn that reports the result is returned for the caller to
    stream through the same continuation driver as standard approvals.
    """
    if continuation.state != "claimed":
        msg = "CLI recovery requires its native claimed continuation"
        raise ValueError(msg)
    store, session = storage.store, storage.session
    # An approval resumes in the scope store it was saved in.
    assert store is not None
    persisted = deepcopy(persisted)
    if runtime_context.turn_restrictions.no_tools:
        metadata = dict(persisted.metadata or {})
        restamp_derived_turn_restrictions(metadata, runtime_context.turn_restrictions)
        persisted.metadata = metadata
    approved = tuple(call for call in continuation.calls if call.approved)
    external = payload.external_requirement
    check_owners = external is None and payload.toolkit != "agent"
    deferred = any(toolkit.name == payload.toolkit for toolkit in build.surface.deferred)
    if check_owners and not deferred:
        validate_approval_tool_owners(tool_owners_by_agent(build), approved, payload.requirements)
    requirements = apply_exact_approval_decisions(deepcopy(payload.requirements), continuation.calls)
    # The saved call is named by the toolkit its approval names until the rebuilt agent binds it, and then by the
    # registered tool it is reached under there, which differs for an implied or preset tool.
    key = ToolKey(payload.toolkit, payload.function)
    call_id = payload.call_id
    arguments = deepcopy(payload.arguments)
    requirement = next((item for item in requirements if item.tool_execution.tool_call_id == call_id), None)
    if external is None and (
        requirement is None
        or not any(
            call.tool_call_id == call_id and call.tool_name == payload.function and call.toolkit_name == payload.toolkit
            for call in continuation.calls
        )
    ):
        msg = "CLI payload no longer matches its exact native approval"
        raise ValueError(msg)
    call_approved = any(call.tool_call_id == call_id for call in approved)
    active_model_name = build.model_name or continuation.runtime_model_name
    run = RunContext(
        run_id=continuation.run_id,
        user_id=continuation.requester_id,
        session=session,
        metadata=deepcopy(persisted.metadata),
        model_name=active_model_name,
        runtime_paths=runtime_context.runtime_paths,
        compaction_requests=None,
        tool_output_reader=bind_tool_output_reader(None if continuation.history_replay_disabled else storage),
    )
    turn = turn or ResponseTurnContext(
        entity_label=continuation.entity_name,
        session_id=continuation.session_id,
        run_id=None,
        correlation_id=continuation.correlation_id or continuation.approval_id,
        reply_to_event_id=runtime_context.reply_to_event_id,
        room_id=continuation.room_id,
        thread_id=continuation.thread_id,
        requester_id=continuation.requester_id,
        matrix_run_metadata=deepcopy(persisted.metadata),
        owner_run=restore_owner_run(persisted) if payload.delegation_depth == 0 else None,
        agent_mode="minimal",
        scheduled_history_budget=continuation.scheduled_history_budget,
    )
    resources = AsyncExitStack()
    catalog: PreparedAgentToolCatalog | None = None
    recovery_owner: LiveTurnTools | None = None
    presentation = CollectedStreamPresentation(
        show_tool_calls=continuation.show_tool_calls,
        response_text=paused_answer.text,
        tool_trace=list(paused_answer.tool_trace),
        track_hidden_tools=True,
        preview_limits=runtime_context.current_config.defaults.tool_trace_preview.to_limits(),
    )
    messages = persisted.messages
    current_start = next((index for index in range(len(messages) - 1, -1, -1) if messages[index].role == "user"), 0)
    completed_messages = [message for message in messages[current_start:] if message.role == "tool"]
    media_results: list[ToolValue] = []

    def call_origin() -> ToolCallOrigin:
        # Where the resumed call ran, which its own events in the reply's tool trace keep.
        return ToolCallOrigin(payload.parent_bash_call_id, key.toolkit)

    async def prepare() -> PreparedAgentToolBinding:
        nonlocal catalog, recovery_owner, key
        catalog = await prepare_minimal_catalog(
            build,
            run=run,
            storage=storage,
            delegation_depth=payload.delegation_depth,
            record=persisted,
        )
        if catalog.is_deferred(payload.toolkit):
            await catalog.bind(key)
        binding = catalog.approved_binding(payload.toolkit, payload.function)
        if check_owners and deferred:
            validate_approval_tool_owners(
                {(build.spec.id, binding.function.name): binding.approval_toolkit},
                approved,
                payload.requirements,
            )
        key = binding.key
        if key.toolkit == "shell":
            lifetime = await resources.enter_async_context(response_cli_lifetime())
            lifetime.continuation_count = continuation.continuation_count
            recovery_owner = bind_minimal_owner(
                build,
                catalog,
                response_context=turn,
                context_documents=minimal_context_documents(build),
                delegation_depth=payload.delegation_depth,
                refresh_scheduler=turn.refresh_scheduler,
                run_child=run_child,
            )
            recovery_owner.checkpoint.resume_saved_parent(payload.parent_bash_call_id)
        return binding

    child_toolkits = {call.tool_call_id: call.toolkit_name for call in continuation.calls}

    def on_child_event(event: object) -> None:
        if isinstance(event, ToolStarted | ToolCompleted):
            child_id = event.call.tool_call_id
            if child_id not in child_toolkits:
                return
            origin = ToolCallOrigin(payload.parent_bash_call_id, child_toolkits[child_id])
            if isinstance(event, ToolCompleted):
                presentation.complete_tool(event.call, origin=origin)
            else:
                presentation.start_tool(event.call, origin=origin)

    result = "Bash was interrupted and its saved command was not resumed."
    controls: list[ReportedCall] = []
    await presentation.publish(progress)
    try:
        if runtime_context.turn_restrictions.no_tools:
            result = NO_TOOLS_DENIAL_MESSAGE
            if requirement is not None:
                denied = replace(requirement.tool_execution.call, result=result, is_error=True)
                presentation.complete_tool(denied, origin=call_origin())
        elif external is not None:
            if run_child is None:
                msg = "CLI delegation recovery requires a child response runner"
                raise RuntimeError(msg)
            binding = await prepare()
            await authorize(binding)
            outcome = await advance_cli_delegation(
                binding,
                external,
                parent_bash_call_id=payload.parent_bash_call_id,
                delegation_depth=payload.delegation_depth,
                refresh_scheduler=turn.refresh_scheduler,
                approval_calls=continuation.calls,
                on_event=on_child_event,
                run_child=run_child,
            )
            if isinstance(outcome, PausedAttempt):
                for tool in outcome.tools:
                    toolkit_name = outcome.toolkit_owners.get(
                        (outcome.approval_agent_name or continuation.entity_name, tool.tool_name),
                    )
                    presentation.start_tool(
                        tool.call,
                        origin=ToolCallOrigin(payload.parent_bash_call_id, toolkit_name),
                    )
                return replace(
                    outcome,
                    response_text=presentation.final_text(),
                    tool_trace=tuple(presentation.tool_trace),
                    continuation_count=continuation.continuation_count,
                )
            presentation.complete_tool(outcome.call, origin=call_origin())
            result = str(outcome.result or "")
        elif not call_approved or call_id == payload.parent_bash_call_id:
            assert requirement is not None
            # An approval for the outer Bash itself never authorizes replaying its script.
            if not call_approved:
                result = requirement.denial_note
            denied = replace(requirement.tool_execution.call, result=result, is_error=True)
            presentation.complete_tool(denied, origin=call_origin())
        else:
            binding = await prepare()
            if recovery_owner is not None:
                events = recovery_owner.execute_shell(
                    binding,
                    call_id,
                    arguments,
                    requirement=requirement,
                    authorize=lambda: authorize(binding),
                    parent=payload.parent_bash_call_id,
                )
            else:
                events = execute_agent_tool_call(
                    binding,
                    call_id,
                    arguments,
                    requirement=requirement,
                    authorize=lambda: authorize(binding),
                )
            stream = stream_cli_events(events)
            async with closing_async_stream(stream):
                async for event in stream:
                    if isinstance(event, ToolStarted | ToolCompleted):
                        # The exact call is represented by its own events below;
                        # nested calls keep their own provenance.
                        if event.call.tool_call_id != call_id:
                            if isinstance(event, ToolStarted):
                                presentation.start_tool(event.call, origin=event.origin)
                            else:
                                presentation.complete_tool(event.call, origin=event.origin)
                            await presentation.publish(progress)
                        continue
                    if isinstance(event, AgentToolCallMedia):
                        media_results.append(event.media)
                        register_cli_media(
                            event.media,
                            context=runtime_context,
                            policy=build.surface.output_file_policy,
                            call_id=call_id,
                        )
                    elif isinstance(event, AgentToolCallStep):
                        if event.kind == "started":
                            presentation.start_tool(event.call, origin=call_origin())
                        else:
                            presentation.complete_tool(event.call, origin=call_origin())
                            result = str(event.call.result or "")
                        if event.kind == "continuation_required":
                            controls.append(event.call)
                        await presentation.publish(progress)
            if recovery_owner is not None:
                controls = recovery_owner.control_calls
        if catalog is not None:
            carry = catalog.snapshot_run_state()
        elif build.spec.toolkit_checkpoints or any(toolkit.checkpoint_key for toolkit in build.surface.deferred):
            # Denying a call or refusing to replay the outer Bash did not build a live catalog.
            carry = await run_blocking_until_complete(
                partial(
                    load_toolkit_run_state,
                    runtime_context.runtime_paths,
                    session_id=run.session_id,
                    run_id=run.run_id,
                    agent_id=build.spec.id,
                ),
            )
        else:
            carry = None
    except ResponsePausedForApproval as pause:
        return replace(pause.paused, continuation_count=continuation.continuation_count)
    finally:
        try:
            if catalog is not None:
                await catalog.close()
        finally:
            await resources.aclose()
    completed_trace, interrupted_trace = split_interrupted_tool_trace(
        persisted.tools,
        preview_limits=presentation.preview_limits,
    )
    known_ids = {entry.tool_call_id for entry in (*completed_trace, *interrupted_trace)}
    for entry in presentation.tool_trace:
        if entry.tool_call_id not in known_ids:
            (completed_trace if entry.type == "tool_call_completed" else interrupted_trace).append(entry)
    turn_input = stored_turn_input(persisted.messages)
    wake_folded = continuation.origin.intent is TurnIntent.JOB_FOLLOW_UP and (
        turn_input.prompt_folded
        or await wake_was_folded(store, session.session_id, owner_scope(session), continuation.source_event_ids)
    )
    prompt = "" if wake_folded else continuation.request_body
    snapshot = build_interrupted_replay_snapshot(
        user_message=continuation.request_body,
        partial_text=paused_answer.text,
        completed_tools=completed_trace,
        interrupted_tools=interrupted_trace,
        run_metadata=owner_run_metadata(persisted.metadata, turn.owner_run),
        response_event_id=continuation.response_event_id,
        # The paused run's metadata marks the thread messages its turn read seen, so the replay run keeps its input.
        turn_input=turn_input,
        prompt_folded=wake_folded,
    )
    # The replay run and the state the recovered call left commit together.
    await write_with_session_state(
        store,
        session,
        lambda opened, state: persist_interrupted_replay_snapshot(
            storage=opened,
            session=session,
            run_id=continuation.run_id,
            snapshot=snapshot,
            state=state,
        ),
    )
    await run_blocking_until_complete(
        partial(delete_toolkit_run_state, runtime_context.runtime_paths, session_id=run.session_id, run_id=run.run_id),
    )
    count = continuation.continuation_count
    decision = continuation_decision_from_tools(controls, original_prompt=prompt, continuation_count=count)
    # A config reload that refused a call of the command, in this recovery or before the restart as the saved run
    # records, ends the turn, as it ends a live minimal turn.
    stopped = reload_stop_text(controls)
    ending = stopped or (persisted.metadata or {}).get(CONFIG_RELOAD_CALL) or decision.limit_message
    if ending is not None:
        presentation.append_text(ending)
        if continuation.show_tool_calls:
            tool_trace_collector.extend(presentation.tool_trace)
        return CompletedApprovalRun(response_text=presentation.final_text(), metadata_content={})
    switch = decision.continuation
    if wake_folded:
        prompt = (
            "[SYSTEM NOTICE - CLI APPROVAL RECOVERY] Continue from the compacted history and saved tool outcome above."
        )
    # Denied, outer-Bash and delegated outcomes changed the presentation without a live event.
    await presentation.publish(progress)
    return CliFollowUpTurn(
        ctx=replace(
            turn,
            prompt_meta=EMPTY_META if wake_folded else MessageMeta(runtime_event=turn_input.prompt_runtime_event),
            matrix_run_metadata=deepcopy(persisted.metadata),
            active_model_name=active_model_name if switch is None else switch.model_name,
            transient_enrichment_items=(
                EnrichmentItem(
                    key="cli_approval_recovery",
                    minimal_required=True,
                    text=f"The previous Bash process was interrupted and was not resumed. Exact saved tool {key.toolkit}.{key.function} decision/result: {result}",
                ),
            ),
            prompt=prompt if switch is None else switch.prompt,
            reusable_build=build if switch is None else None,
            # The driver may discard even a reusable build (e.g. an active goal adds owner tools).
            initial_toolkit_state=InitialToolkitState(carry),
            delegation_depth=payload.delegation_depth,
            media=MediaInputs(
                images=(
                    *(item for message in completed_messages for item in message.images or ()),
                    *(item for media in media_results for item in media.images),
                ),
                audio=(
                    *(item for message in completed_messages for item in message.audio or ()),
                    *(item for media in media_results for item in media.audios),
                ),
                videos=(
                    *(item for message in completed_messages for item in message.videos or ()),
                    *(item for media in media_results for item in media.videos),
                ),
                files=(
                    *(item for message in completed_messages for item in message.files or ()),
                    *(item for media in media_results for item in media.files),
                ),
            ),
        ),
        presentation=presentation,
        initial_continuation_count=count + int(switch is not None),
    )
