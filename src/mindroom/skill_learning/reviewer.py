"""Review compact evidence with skill-only tools and an optional candidate filter."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import BaseModel

from mindroom.agent_loop.helper import complete_prompt
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, EndRun, LoopHooks, SendRequest, run_model_loop
from mindroom.agent_loop.output_limit import OutputLimitPolicy
from mindroom.agent_loop.prompt import join_sections
from mindroom.agent_loop.spec import RunContext, UnstoredSession
from mindroom.agent_loop.structured import output_format_prompt
from mindroom.agent_loop.tools import PreparedTools
from mindroom.ai_policy import with_agent_ai_policy_scope
from mindroom.custom_tools.skill_manage import SkillManageTools
from mindroom.helper_usage import HelperUsageOwner, record_helper_usage
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, RequestOverrides
from mindroom.llm.runs import RunRecord
from mindroom.llm.usage import RunMetrics
from mindroom.logging_config import get_logger
from mindroom.model_usage import context_input_tokens_from_counts
from mindroom.providers import registry as provider_registry
from mindroom.redaction import redact_sensitive_text
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.skill_learning.tools import SkillTools, load_skill_catalog
from mindroom.skill_learning.transcript import build_standing_context_index
from mindroom.tool_system.runtime_context import payload_logging_vetoed
from mindroom.tool_system.skills import SkillsToolkit
from mindroom.tool_system.tool_schema import validated_entrypoint
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from mindroom.agent_loop.model_loop import LoopState, RequestDecision
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider, ToolSpec
    from mindroom.skill_learning.tools import ReviewProgress
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["editor_model_name", "review_conversation"]

logger = get_logger(__name__)


class _TriageDecision(BaseModel):
    """A proposed rule for the editor to verify, or a decision not to review."""

    decision: Literal["NO_OP", "UPDATE"]
    target_skill: str | None
    category: Literal["none", "B1_preference_workflow", "B2_non_inferable_trap"]
    evidence_quote: str
    proposed_rule: str


def editor_model_name(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    identity: ToolExecutionIdentity | None,
) -> str:
    """Use the editor alias or the agent's current room or thread model, without chat-only substitutes."""
    return (
        config.agents[agent_name].skill_learning.model
        or resolve_turn_model(
            config,
            runtime_paths,
            ModelScope(
                entity=agent_name,
                room_id=identity.room_id if identity is not None else None,
                thread_id=identity.resolved_thread_id if identity is not None else None,
            ),
            None,
        ).model_name
    )


def _review_tools(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    tools: SkillTools,
) -> PreparedTools:
    # Reuse the chat schemas, but never their runtime, job or confirmation middleware.
    (read,) = adapt_toolkit(tools.configured or SkillsToolkit({}, workspace_roots={})).functions
    (manage,) = adapt_toolkit(SkillManageTools(agent_name, config, runtime_paths, tools.skills_root)).functions
    return PreparedTools(
        functions={
            "skill": replace(read, entrypoint=validated_entrypoint(tools.skill)),
            "skill_manage": replace(manage, entrypoint=validated_entrypoint(tools.skill_manage)),
        },
    )


def _input_limit(config: Config, model_name: str, max_input_tokens: int) -> int:
    window = config.models[model_name].context_window
    return max_input_tokens if window is None else min(max_input_tokens, int(window * 0.75))


def _fit_evidence(
    model: ModelProvider,
    limit: int,
    system: str,
    *,
    tools: tuple[ToolSpec, ...] = (),
    output_schema: type[BaseModel] | None = None,
    sections: Sequence[tuple[str, str]],
) -> str | None:
    """Spend the request budget on redacted sections in priority order, including the prompt and schema overhead."""
    system_messages = (Message(role="system", content=system),) if system else ()

    def fits(text: str) -> bool:
        request = ModelRequest(
            messages=(*system_messages, Message(role="user", content=text)),
            tools=tools,
            output_schema=output_schema,
        )
        return model.request_tokens(request) <= limit

    def fit_prefix(text: str, best: str, *, before: str = "", after: str = "") -> str:
        low, high = 1, len(text) - 1
        while low <= high:
            size = (low + high) // 2
            prefix = text[:size]
            # Prefer a complete line near the cut; a code-point slice keeps longer lines valid UTF-8.
            newline = prefix.rfind("\n", max(0, size - 160))
            if newline > 0:
                prefix = prefix[:newline]
            candidate = f"{before}{prefix.rstrip()}\n… [truncated]{after}"
            if fits(candidate):
                best = candidate
                low = size + 1
            else:
                high = size - 1
        return best

    rendered = [f"{title}:\n{text or '(none)'}" for title, text in sections]
    full = "\n\n".join(rendered)
    if fits(full):
        return full
    for index in reversed(range(len(sections))):
        title, text = sections[index]
        rendered[index] = f"{title}:\n(omitted: input budget)"
        omitted = "\n\n".join(rendered)
        if fits(omitted):
            before = "\n\n".join((*rendered[:index], f"{title}:\n"))
            after = "".join(f"\n\n{section}" for section in rendered[index + 1 :])
            return fit_prefix(text, omitted, before=before, after=after)
    # In a particularly tight window, even the omission labels may not fit. Spend that space on the digest instead.
    transcript = sections[0][1]
    if fits(transcript):
        return transcript
    return (fit_prefix(transcript, "") or None) if fits("") else None


async def _triage(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    identity: ToolExecutionIdentity | None,
    owner: HelperUsageOwner,
    limit: int,
    sections: Sequence[tuple[str, str]],
    *,
    logging_config_provider: Callable[[], Config | None] | None,
) -> _TriageDecision | None:
    try:
        model = await provider_registry.abuild_model_provider(
            config,
            runtime_paths,
            model_name,
            execution_identity=identity,
            purpose="memory",
            logging_config_provider=logging_config_provider,
        )
        prompt = config.get_prompt("SKILL_TRIAGE_PROMPT")
        system = join_sections((prompt, output_format_prompt(model.capabilities, _TriageDecision)))
        evidence = _fit_evidence(model, limit, system, output_schema=_TriageDecision, sections=sections)
        if evidence is None:
            logger.info("Skill review triage prompt exceeds its input budget", budget_tokens=limit)
            return None
        result = await complete_prompt(
            model,
            evidence,
            instructions=(prompt,),
            schema=_TriageDecision,
            overrides=RequestOverrides(prompt_cache=False),
        )
        await record_helper_usage(
            result.usage,
            owner=owner,
            kind="skill_learning",
            requester_id=identity.requester_id if identity is not None else None,
        )
    except Exception:
        logger.exception(
            "Skill review triage failed",
            exc_info=not payload_logging_vetoed(config, logging_config_provider=logging_config_provider),
        )
        return None
    decision = result.content
    return decision if isinstance(decision, _TriageDecision) else None


def _context_tokens(config: Config, model: ModelProvider, model_name: str, metrics: RunMetrics) -> int:
    """Return reported input tokens, including prompt-cache reads and writes."""
    return (
        context_input_tokens_from_counts(
            input_tokens=metrics.tokens.input_tokens,
            cache_read_tokens=metrics.tokens.cache_read_tokens,
            cache_write_tokens=metrics.tokens.cache_write_tokens,
            provider=model.identity.provider,
            configured_provider=config.models[model_name].provider,
            model_id=model.identity.id,
        )
        or 0
    )


def _review_hooks(
    config: Config,
    model: ModelProvider,
    model_name: str,
    metrics: RunMetrics,
    limit: int,
) -> tuple[LoopHooks, Callable[[], bool]]:
    spent = last_reported = last_estimate = 0
    budget_stopped = False

    async def within_budget(state: LoopState) -> RequestDecision:
        nonlocal spent, last_reported, last_estimate, budget_stopped
        reported = _context_tokens(config, model, model_name, metrics)
        # Charge an estimate for requests whose provider omitted input usage.
        spent += (reported - last_reported) or last_estimate
        last_reported = reported
        last_estimate = model.request_tokens(state.request())
        if spent + last_estimate <= limit:
            return SendRequest()
        budget_stopped = True
        logger.info("Skill review reached its input budget", budget_tokens=limit, spent_tokens=spent)
        return EndRun()

    output_limit = OutputLimitPolicy()
    hooks = LoopHooks(
        before_request=(within_budget,),
        answer_tool_calls=output_limit.answer_tool_calls,
        retry_empty_output=output_limit.retry_empty_output,
    )
    return hooks, lambda: budget_stopped


@with_agent_ai_policy_scope
async def review_conversation(
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    session_id: str,
    identity: ToolExecutionIdentity | None,
    skills_root: Path,
    progress: ReviewProgress,
    transcript: str,
    logging_config_provider: Callable[[], Config | None] | None = None,
) -> bool:
    """Report whether the review succeeded, recording each skill write as it lands."""
    storage = partial(create_session_storage, agent_name, config, runtime_paths, execution_identity=identity)

    standing = await asyncio.to_thread(build_standing_context_index, config, skills_root.parent, agent_name)
    catalog = await asyncio.to_thread(load_skill_catalog, config, runtime_paths, agent_name, skills_root)
    names = "\n".join(
        f"- {entry.name} ({entry.owner}): {entry.description}"
        for entry in sorted(catalog.entries.values(), key=lambda item: item.name)
    )
    sections = [
        ("Session digest", transcript),
        ("Skill catalog", redact_sensitive_text(names, max_length=12_000)),
        ("Standing context index", standing),
    ]
    settings = config.agents[agent_name].skill_learning
    owner = HelperUsageOwner(storage_factory=storage, session_id=session_id)
    if (triage_model := settings.triage_model) is not None:
        triage_limit = _input_limit(config, triage_model, settings.max_input_tokens)
        hypothesis = await _triage(
            config,
            runtime_paths,
            triage_model,
            identity,
            owner,
            triage_limit,
            sections,
            logging_config_provider=logging_config_provider,
        )
        if hypothesis is None:
            return False
        if hypothesis.decision == "NO_OP":
            return True
        proposed = redact_sensitive_text(
            (
                f"Category: {hypothesis.category}\nTarget: {hypothesis.target_skill or '(none)'}"
                f"\nEvidence quote: {hypothesis.evidence_quote}\nProposed rule: {hypothesis.proposed_rule}"
            ),
            max_length=1_000,
        )
        sections.insert(1, ("Unverified Stage 1 hypothesis", proposed))

    model_name = editor_model_name(config, runtime_paths, agent_name, identity)
    model = await provider_registry.abuild_model_provider(
        config,
        runtime_paths,
        model_name,
        execution_identity=identity,
        purpose="memory",
        logging_config_provider=logging_config_provider,
    )
    limit = _input_limit(config, model_name, settings.max_input_tokens)
    tools = SkillTools(skills_root, catalog.entries, catalog.reserved_names, progress, configured=catalog.skills)
    prepared_tools = _review_tools(config, runtime_paths, agent_name, tools)
    system = config.get_prompt("SKILL_REVIEW_PROMPT")
    specs = prepared_tools.specs()
    half = limit // 2
    # The next request repeats the prompt and adds a tool call/result. Leave 256 tokens for a short read.
    for share in (half - 128, half, limit):
        evidence = _fit_evidence(model, share, system, tools=specs, sections=sections)
        if evidence is not None:
            break
    if evidence is None:
        logger.info("Skill review editor prompt exceeds its input budget", budget_tokens=limit)
        return False
    messages = [Message(role="system", content=system)] if system else []
    messages.append(Message(role="user", content=evidence))
    initial_messages = len(messages)
    metrics = RunMetrics()
    hooks, budget_stopped = _review_hooks(config, model, model_name, metrics, limit)
    record = RunRecord(
        run_id=uuid4().hex,
        session_id=session_id,
        model=model.identity.id,
        model_provider=model.identity.provider,
        metrics=metrics,
        agent_id=agent_name,
    )
    try:
        async for _ in run_model_loop(
            model,
            messages,
            prepared_tools,
            record=record,
            run=RunContext(run_id=record.run_id, session=UnstoredSession(session_id)),
            hooks=hooks,
            max_tool_calls_per_turn=settings.max_tool_calls,
            request_template=replace(EMPTY_REQUEST, overrides=RequestOverrides(prompt_cache_ttl="5m")),
        ):
            pass
    finally:
        if record.model_calls:
            # Record usage even when a request leaves no replayable reply.
            record.messages = messages[initial_messages:]
            await record_helper_usage(
                record,
                owner=owner,
                kind="skill_learning",
                requester_id=identity.requester_id if identity is not None else None,
            )
    logger.info(
        "Skill review model run finished",
        model_requests=record.model_calls or 0,
        input_tokens=_context_tokens(config, model, model_name, metrics),
        cache_read_tokens=metrics.tokens.cache_read_tokens,
    )
    return not (budget_stopped() and not progress.changes and not messages[initial_messages:])
