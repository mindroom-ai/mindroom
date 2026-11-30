"""One skill review: Hermes' fork of the agent's final request, or a digest replay when the request cannot be forked.

Like Hermes' default review, the fork replays the finished response's final request on the same model with its
request settings unchanged and appends the review prompt, so the review sees the conversation verbatim. Its tools are
the definitions that request offered, with the wait budget it offered for calls that could become jobs, so the
provider can reuse the conversation's cached prefix; the review runs its calls itself and ignores that budget.
Only the skill tools execute; every other tool keeps its definition and answers that it is not available. When the
review uses another model, or the response left no request to fork, the review replays the stored conversation as a
digest instead, like Hermes' routed review.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, EndRun, LoopHooks, SendRequest, run_model_loop
from mindroom.agent_loop.output_limit import output_limit_policy
from mindroom.agent_loop.run import own_model_messages
from mindroom.agent_loop.spec import RunContext, UnstoredSession
from mindroom.agent_loop.tools import PreparedTools
from mindroom.custom_tools.dynamic_tools import DynamicToolsToolkit
from mindroom.custom_tools.skill_manage import SkillManageTools
from mindroom.helper_usage import HelperUsageOwner, record_run_usage
from mindroom.history.session_runs import ROOM_MODEL_LOCKED_RUN_METADATA_KEY
from mindroom.llm.messages import Message
from mindroom.llm.prompt_cache import assess_idle_prompt_cache, carried_answered_audio, prompt_activity_window
from mindroom.llm.provider import DeferredTools
from mindroom.llm.runs import RunRecord
from mindroom.llm.tool_search import resolve_call_tool_calls
from mindroom.llm.usage import RunMetrics
from mindroom.logging_config import get_logger
from mindroom.model_usage import context_input_tokens_from_counts
from mindroom.providers import registry as provider_registry
from mindroom.room_settings import room_history_cutoff_ms
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.skill_learning.tools import SkillCatalog, SkillTools, load_skill_catalog
from mindroom.skill_learning.transcript import conversation_messages, render_transcript
from mindroom.token_counting.counts import count, fit_text
from mindroom.tool_jobs.background_after import application_arguments
from mindroom.tool_system.dynamic_toolkits import DeferredToolkit, ToolDeferral
from mindroom.tool_system.tool_function import ToolFunction
from mindroom.tool_system.tool_schema import validated_entrypoint
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from mindroom.agent_loop.model_loop import LoopState, RequestDecision
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.conversation_text import Utterance
    from mindroom.llm.provider import ModelProvider, ModelRequest, TokenCounter, ToolSpec
    from mindroom.llm.usage import MessageMetrics
    from mindroom.session_storage.types import ConversationSession
    from mindroom.skill_learning.capture import CapturedRequest
    from mindroom.skill_learning.tools import ReviewProgress
    from mindroom.tool_system.invocation import ToolCall, ToolNext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

logger = get_logger(__name__)
_NO_DEFERRED_TOOLS = DeferredTools()

# Hermes caps one review fork at 16 iterations and 75% of the review model's context window, at most 600k input
# tokens across all of its requests, falling back to 120k when the window is unknown.
_REVIEW_MAX_TOOL_CALLS = 16
_INPUT_CONTEXT_FRACTION = 0.75
_MAX_INPUT_TOKENS = 600_000
_FALLBACK_INPUT_TOKENS = 120_000
# Each request of a review resends the conversation, whether a fork's full request or a digest replay's transcript,
# and fork compaction is absent, so the conversation may use a quarter of the budget to leave room for more requests.
_CONVERSATION_BUDGET_SHARE = 4
# Renders of a replayed review's transcript, each with a character budget shrunk by the last one's overshoot.
_TRANSCRIPT_FIT_PASSES = 4
# The skill tools a review runs, as the review prompt describes them, in the order it lists them.
_SKILL_TOOL_LINES = {
    "skill_manage": 'skill_manage(action, name, ...): action "create" (full SKILL.md in content), "patch" '
    '(old_string/new_string, optionally file_path), "edit" (full SKILL.md replacement in content), "write_file" '
    '(file_path and file_content), or "remove_file" (file_path).',
    "skill": 'skill(action, name, path=None): action "instructions" loads a skill\'s full SKILL.md, its owner, '
    'and its support files (omit path); "reference" or "script" loads one support file under references/ or '
    "scripts/ (scripts never run in a review).",
}


@dataclass(frozen=True)
class _ReviewRequest:
    """One review's model and first messages, the tool definitions it offers, and the settings of its requests.

    ``tools`` holds the functions that answer the model's calls, which may be fewer than ``definitions``.
    """

    model: ModelProvider
    model_name: str
    messages: list[Message]
    definitions: tuple[ToolSpec, ...]
    tools: PreparedTools
    settings: ModelRequest
    forked: bool
    deferred_runnable: frozenset[str] = frozenset()


def _transcript_budget_chars(counter: TokenCounter, messages: Sequence[Sequence[Utterance]], budget_tokens: int) -> int:
    """Return how many characters of this conversation fit ``budget_tokens``, as the review model counts them."""
    text = "\n".join(part.unredacted for message in messages for part in message)
    tokens = count(counter, text)
    return budget_tokens * len(text) // tokens if tokens else budget_tokens


def _review_transcript(
    messages: Sequence[Sequence[Utterance]],
    summary: str | None,
    counter: TokenCounter,
    budget_tokens: int,
) -> str:
    """Render the transcript within ``budget_tokens`` as the review model counts the rendered text.

    The rendered text keeps the newest messages whole and digests older ones, so its rate of characters per token
    differs from the conversation's; each pass shrinks the character budget by how far the last one overshot.
    """
    budget_chars = _transcript_budget_chars(counter, messages, budget_tokens)
    for _ in range(_TRANSCRIPT_FIT_PASSES):
        transcript = render_transcript(messages, summary=summary, budget_chars=budget_chars)
        tokens = count(counter, transcript)
        if tokens <= budget_tokens:
            return transcript
        budget_chars = budget_chars * budget_tokens // tokens
    # The renderer keeps whole recent messages up to a floor, which a small budget can be below; the newest text is
    # the evidence a review needs most, so the start gives way.
    return fit_text(
        transcript,
        budget_tokens,
        lambda text: count(counter, text),
        notice="[Earlier transcript omitted to fit the review budget.]\n",
        keep="end",
    )


def _review_input_budget_tokens(config: Config, model_name: str) -> int:
    """Return the aggregate input budget of one review."""
    context_window = config.models[model_name].context_window
    if context_window is None:
        return _FALLBACK_INPUT_TOKENS
    return min(_MAX_INPUT_TOKENS, int(context_window * _INPUT_CONTEXT_FRACTION))


async def _run_in_review(call: ToolCall, call_next: ToolNext) -> object:
    """Run a call in the review itself, without the wait budget a forked definition offers: no review call is a job."""
    return await call_next(application_arguments(call.arguments))


def _review_tools(
    definitions: Sequence[ToolSpec],
    tools: SkillTools,
    *,
    awaiting_decision: frozenset[str] = frozenset(),
    deferred_tools: DeferredTools = _NO_DEFERRED_TOOLS,
) -> tuple[PreparedTools, list[str], frozenset[str]]:
    """Answer the calls of every tool the request defines, but run only the skill tools, as the review's.

    Like Hermes' denial message, every other tool answers with the skill tools the review can use. A tool whose call
    waits for a decision (``awaiting_decision``) gets no function, so the loop answers that it does not exist or is not
    available instead of pausing the review. When portable tool search defers a runnable skill tool, ``tool_search``
    returns only those deferred skill definitions and ``call_tool`` answers unresolved calls with a retry hint while
    ``resolve_call_tool_calls`` rewrites only ``call_tool`` calls targeting deferred runnable skill tools before
    dispatch.
    """
    # The functions run the review's own methods, which validate their arguments as the agent's coercing functions
    # would, such as refusing an action outside the enum.
    entrypoints: dict[str, Callable[..., Any]] = {
        "skill_manage": validated_entrypoint(tools.skill_manage),
        "skill": validated_entrypoint(tools.skill),
    }
    answered = {definition.name: definition for definition in definitions if definition.name not in awaiting_decision}
    runnable = [name for name in _SKILL_TOOL_LINES if name in answered]
    deferred_runnable = (
        [answered[name] for name in runnable if name in deferred_tools.names] if deferred_tools.portable else []
    )
    if deferred_runnable:
        if "tool_search" in answered:
            deferred_toolkits = tuple(
                DeferredToolkit(
                    deferral=ToolDeferral(domain_name=definition.name, description="", instructions=None),
                    functions=(
                        ToolFunction(
                            name=definition.name,
                            description=definition.description,
                            parameters=definition.parameters,
                            entrypoint=entrypoints[definition.name],
                        ),
                    ),
                )
                for definition in deferred_runnable
            )
            entrypoints["tool_search"] = validated_entrypoint(
                DynamicToolsToolkit(deferred_toolkits=lambda: deferred_toolkits).tool_search,
            )
        if "call_tool" in answered:
            deferred_names = _listing([definition.name for definition in deferred_runnable])
            example_name = deferred_runnable[0].name

            async def review_call_tool(name: str = "", arguments: object = None, **_extra: object) -> str:
                del arguments
                subject = f"'{name}' was not called" if name else "Nothing was called"
                return (
                    f"{subject}. In this review, call {deferred_names} via "
                    f'call_tool(name="{example_name}", arguments={{...}}) with arguments as a JSON object.'
                )

            entrypoints["call_tool"] = review_call_tool

    async def deny(**_arguments: object) -> str:
        verb = "runs" if len(runnable) == 1 else "run"
        return f"This tool is not available during a skill review; only {_listing(runnable)} {verb} here."

    functions = {
        name: ToolFunction(
            name=name,
            description=definition.description,
            parameters=definition.parameters,
            entrypoint=entrypoints.get(name, deny),
            middleware=(_run_in_review,),
        )
        for name, definition in answered.items()
    }
    return PreparedTools(functions=functions), runnable, frozenset(d.name for d in deferred_runnable)


def _listing(names: Sequence[str]) -> str:
    return " and ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + f", and {names[-1]}"


def _review_prompt(
    config: Config,
    catalog: SkillCatalog,
    runnable: Sequence[str],
    *,
    deferred_tools: DeferredTools = _NO_DEFERRED_TOOLS,
    has_tool_search: bool = False,
) -> str:
    owners = "\n".join(
        f"- {entry.name} ({entry.owner}): {entry.description}"
        for entry in sorted(catalog.entries.values(), key=lambda item: item.name)
    )
    tool_lines = "\n".join(f"- {_SKILL_TOOL_LINES[name]}" for name in runnable)
    deferred_note = ""
    restriction = (
        f"You can only call {_listing(runnable)} in this review; every other tool answers that it is not "
        "available, so do not call one."
    )
    if "skill_manage" in deferred_tools.names:
        if deferred_tools.portable:
            search_hint = (
                ' (or call `tool_search(query="skill_manage")` first for its schema)' if has_tool_search else ""
            )
            deferred_note = (
                "\n`skill_manage` is deferred in this conversation; call it through "
                f'`call_tool(name="skill_manage", arguments={{...}})`{search_hint}.'
            )
            via_tools = "`call_tool` and `tool_search`" if has_tool_search else "`call_tool`"
            restriction = (
                f"You can only use {_listing(runnable)} in this review (calling `skill_manage` through {via_tools}); "
                "every other tool answers that it is not available, so do not call one."
            )
        else:
            deferred_note = (
                "\n`skill_manage` is deferred in this conversation and may require tool search before calling."
            )
    return (
        f"{config.get_prompt('SKILL_REVIEW_PROMPT')}\nTools:\n{tool_lines}{deferred_note}\n\n"
        f"Skills and their owners:\n{owners or '(none yet)'}\n\n"
        f"{restriction}"
    )


def _fork(
    config: Config,
    agent_name: str,
    captured: CapturedRequest | None,
    tools: SkillTools,
    catalog: SkillCatalog,
) -> _ReviewRequest | None:
    """Return the fork of the response's final request, or None when the review cannot reuse it."""
    if captured is None or config.agents[agent_name].skill_learning.model not in {None, captured.model_name}:
        return None
    request = captured.request
    final = request.messages[-1] if request.messages else None
    # A loop that stopped after a tool call, or that its request cap ended before the model answered the results,
    # left no final answer to continue.
    if final is None or final.role != "assistant" or final.tool_calls or not final.content:
        return None
    earliest, latest = prompt_activity_window(final) or (None, None)
    if (
        final.meta.attempt_rewritten
        or (
            "audio" not in captured.model.capabilities.omitted_media
            and carried_answered_audio(request.messages, len(request.messages) - 1)
        )
        or not assess_idle_prompt_cache(
            captured.model.capabilities.prompt_cache,
            last_touched_at=latest,
            earliest_touched_at=earliest,
            now=time.time(),
            prompt_cache_override=request.overrides.prompt_cache,
        ).is_warm
    ):
        return None
    sent = _context_tokens(config, captured.model, captured.model_name, final.metrics)
    if sent * _CONVERSATION_BUDGET_SHARE > _review_input_budget_tokens(config, captured.model_name):
        return None
    # A gated call pauses its run, asks as its job, or runs elsewhere.
    awaiting_decision = frozenset(function.name for function in captured.functions if function.gate is not None)
    functions, runnable, deferred_runnable = _review_tools(
        request.tools,
        tools,
        awaiting_decision=awaiting_decision,
        deferred_tools=request.deferred_tools,
    )
    if "skill_manage" not in runnable or (
        "skill_manage" in deferred_runnable and "call_tool" not in functions.functions
    ):
        return None
    return _ReviewRequest(
        model=captured.model,
        model_name=captured.model_name,
        messages=[
            *request.messages,
            Message(
                role="user",
                content=_review_prompt(
                    config,
                    catalog,
                    runnable,
                    deferred_tools=request.deferred_tools,
                    has_tool_search="tool_search" in functions.functions,
                ),
            ),
        ],
        definitions=tuple(request.tools),
        tools=functions,
        # The loop sends its own messages and tools with the response's request settings. It only reads the system
        # prompt the conversation holds, for the cached prefix: the conversation may have moved on.
        settings=replace(
            request,
            messages=(),
            tools=(),
            prompt_hold_pin=[],
            overrides=replace(request.overrides, wait_for_connectivity=False),
        ),
        forked=True,
        deferred_runnable=deferred_runnable,
    )


def _agent_skill_definitions(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    skills_root: Path,
    catalog: SkillCatalog,
) -> tuple[ToolSpec, ...]:
    """Return the agent's own skill tool definitions for a review that has no request of the agent to fork.

    They are sorted by name, as every request of an agent offers its tools.
    """
    toolkits = [
        *([catalog.skills] if catalog.skills is not None else []),
        SkillManageTools(agent_name, config, runtime_paths, skills_root),
    ]
    definitions = [function.definition() for toolkit in toolkits for function in adapt_toolkit(toolkit).functions]
    return tuple(sorted(definitions, key=lambda definition: definition.name))


def _replay_model_name(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    identity: ToolExecutionIdentity | None,
    captured: CapturedRequest | None,
) -> str:
    """Return the review model, which defaults to the model the reviewed response used in its room and thread."""
    if (model_name := config.agents[agent_name].skill_learning.model) is not None:
        return model_name
    if captured is not None:
        return captured.model_name
    return resolve_turn_model(
        config,
        runtime_paths,
        ModelScope(
            entity=agent_name,
            room_id=identity.room_id if identity is not None else None,
            thread_id=identity.resolved_thread_id if identity is not None else None,
        ),
        None,
    ).model_name


async def _replay(
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    session_id: str,
    identity: ToolExecutionIdentity | None,
    skills_root: Path,
    catalog: SkillCatalog,
    tools: SkillTools,
    captured: CapturedRequest | None,
    session: ConversationSession | None,
) -> _ReviewRequest | None:
    """Return a review that replays the stored conversation as a digest, like Hermes' routed review.

    Returns None when the conversation has no stored session left to review.
    """
    model_name = _replay_model_name(config, runtime_paths, agent_name, identity, captured)
    if session is None:
        session = await asyncio.to_thread(_load_session, config, runtime_paths, agent_name, session_id, identity)
    if session is None:
        return None
    model = provider_registry.build_model_provider(config, runtime_paths, model_name, execution_identity=identity)
    messages = await asyncio.to_thread(conversation_messages, session)
    transcript = await asyncio.to_thread(
        _review_transcript,
        messages,
        session.summary.text if session.summary is not None else None,
        model.token_counter,
        _review_input_budget_tokens(config, model_name) // _CONVERSATION_BUDGET_SHARE,
    )
    definitions = await asyncio.to_thread(
        _agent_skill_definitions,
        config,
        runtime_paths,
        agent_name,
        skills_root,
        catalog,
    )
    functions, runnable, _ = _review_tools(definitions, tools)
    evidence = (
        "The conversation to review is supplied inside <conversation> tags as a transcript of the stored turns.\n"
        f"<conversation>\n{transcript}\n</conversation>"
    )
    return _ReviewRequest(
        model=model,
        model_name=model_name,
        messages=[Message(role="user", content=f"{evidence}\n\n{_review_prompt(config, catalog, runnable)}")],
        definitions=definitions,
        tools=functions,
        settings=EMPTY_REQUEST,
        forked=False,
    )


def _context_tokens(config: Config, model: ModelProvider, model_name: str, metrics: MessageMetrics | RunMetrics) -> int:
    """Return the input that requests reported, counting prompt-cache reads and writes."""
    identity = model.identity
    return (
        context_input_tokens_from_counts(
            input_tokens=metrics.tokens.input_tokens,
            cache_read_tokens=metrics.tokens.cache_read_tokens,
            cache_write_tokens=metrics.tokens.cache_write_tokens,
            provider=identity.provider,
            configured_provider=config.models[model_name].provider,
            model_id=identity.id,
        )
        or 0
    )


def _review_hooks(
    config: Config,
    review: _ReviewRequest,
    metrics: RunMetrics,
    may_learn: Callable[[], bool],
) -> LoopHooks:
    """Return the hooks of one review's loop: its input budget, the tool definitions it offers, and its output limit.

    Like an agent's reply, a review answers the tool calls of a response the output limit cut off instead of running
    them, so a truncated skill_manage call never writes a truncated skill.
    """
    budget_tokens = _review_input_budget_tokens(config, review.model_name)

    async def within_budget(_state: LoopState) -> RequestDecision:
        if not may_learn():
            return EndRun()
        # Like Hermes, the review ends before its next request once the input it sent reached the budget.
        if (spent := _context_tokens(config, review.model, review.model_name, metrics)) < budget_tokens:
            return SendRequest()
        logger.info("Skill review reached its input budget", budget_tokens=budget_tokens, spent_tokens=spent)
        return EndRun()

    async def offer_definitions(state: LoopState) -> RequestDecision:
        # The loop offers only the tools that answer calls; the review offers every definition of its request.
        state.tools = review.definitions
        return SendRequest()

    return LoopHooks(
        before_request=(within_budget, offer_definitions),
        answer_tool_calls=output_limit_policy(),
        rewrite_tool_calls=(
            (lambda calls, _names: resolve_call_tool_calls(calls, review.deferred_runnable))
            if review.deferred_runnable
            else None
        ),
    )


def _load_session(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    session_id: str,
    identity: ToolExecutionIdentity | None,
    *,
    cutoff_ms: int | None = None,
) -> ConversationSession | None:
    """Load only a session whose stored turns and compaction history are safe to replay."""
    storage = create_session_storage(agent_name, config, runtime_paths, execution_identity=identity)
    session = storage.load_session(session_id)
    if session is None or (cutoff_ms is not None and session.created_at <= cutoff_ms // 1000):
        return None
    if any((run.metadata or {}).get(ROOM_MODEL_LOCKED_RUN_METADATA_KEY) is True for run in session.runs):
        return None
    return session


async def review_conversation(
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    session_id: str,
    identity: ToolExecutionIdentity | None,
    skills_root: Path,
    captured: CapturedRequest | None,
    progress: ReviewProgress,
    may_learn: Callable[[], bool] | None = None,
    thread_started_at_ms: int | None = None,
) -> None:
    """Run one review, recording each skill it creates or updates in ``progress`` as the write lands."""
    room_id = identity.room_id if identity is not None else None
    cutoff_ms = None if room_id is None else room_history_cutoff_ms(runtime_paths, room_id)

    def still_allowed() -> bool:
        return (may_learn is None or may_learn()) and (
            room_id is None or room_history_cutoff_ms(runtime_paths, room_id) == cutoff_ms
        )

    # A newly stored session in an old thread can still replay private Matrix events, and a newer
    # capture or summary in an old session can carry them even if the original runs were compacted away.
    if cutoff_ms is not None and (thread_started_at_ms is None or thread_started_at_ms <= cutoff_ms):
        return
    session = None
    if room_id is not None:
        session = await asyncio.to_thread(
            _load_session,
            config,
            runtime_paths,
            agent_name,
            session_id,
            identity,
            cutoff_ms=cutoff_ms,
        )
        if session is None:
            return
        if (
            cutoff_ms is not None
            and captured is not None
            and not any(run.run_id == captured.run_id for run in session.runs)
        ):
            captured = None
    catalog = await asyncio.to_thread(load_skill_catalog, config, runtime_paths, agent_name, skills_root)
    if not still_allowed():
        return
    tools = SkillTools(
        skills_root,
        dict(catalog.entries),
        catalog.reserved_names,
        progress=progress,
        may_learn=still_allowed,
    )
    review = _fork(config, agent_name, captured, tools, catalog) or await _replay(
        config=config,
        runtime_paths=runtime_paths,
        agent_name=agent_name,
        session_id=session_id,
        identity=identity,
        skills_root=skills_root,
        catalog=catalog,
        tools=tools,
        captured=captured,
        session=session,
    )
    if review is None:
        return
    invocation_id = uuid4().hex
    model_identity = review.model.identity
    # The loop adds the usage of each of the review's requests to the record's metrics.
    metrics = RunMetrics()
    record = RunRecord(
        run_id=invocation_id,
        session_id=session_id,
        model=model_identity.id,
        model_provider=model_identity.provider,
        metrics=metrics,
        # A review that reaches its request cap logs it under the reviewed agent.
        agent_id=agent_name,
    )
    messages = list(review.messages)
    try:
        events = run_model_loop(
            review.model,
            messages,
            review.tools,
            record=record,
            run=RunContext(run_id=invocation_id, session=UnstoredSession(session_id)),
            hooks=_review_hooks(config, review, metrics, still_allowed),
            max_tool_calls_per_turn=_REVIEW_MAX_TOOL_CALLS,
            request_template=review.settings,
        )
        async for _event in events:
            pass
    finally:
        # Only the review's own replies, whose metrics give the usage report its requests. The usage counts against
        # the conversation it reviewed, also when a timeout or a stop ended the review.
        record.messages = messages[len(review.messages) :]
        if record.messages:
            await record_run_usage(
                record,
                owner=HelperUsageOwner(
                    storage_factory=partial(
                        create_session_storage,
                        agent_name,
                        config,
                        runtime_paths,
                        execution_identity=identity,
                    ),
                    session_id=session_id,
                ),
                kind="skill_learning",
                requester_id=identity.requester_id if identity is not None else None,
            )
    logger.info(
        "Skill review model run finished",
        forked=review.forked,
        model_requests=len(own_model_messages(record)),
        input_tokens=_context_tokens(config, review.model, review.model_name, metrics),
        cache_read_tokens=metrics.tokens.cache_read_tokens,
    )
