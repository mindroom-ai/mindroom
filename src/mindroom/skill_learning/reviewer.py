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
from mindroom.agent_loop.spec import RunContext, UnstoredSession
from mindroom.agent_loop.tools import PreparedTools
from mindroom.ai_policy import with_agent_ai_policy_scope
from mindroom.custom_tools.skill_manage import SkillManageTools
from mindroom.helper_usage import HelperUsageOwner, record_helper_usage
from mindroom.llm.messages import Message
from mindroom.llm.provider import RequestOverrides
from mindroom.llm.runs import RunRecord
from mindroom.llm.usage import RunMetrics
from mindroom.logging_config import get_logger
from mindroom.model_usage import context_input_tokens_from_counts
from mindroom.providers import registry as provider_registry
from mindroom.redaction import redact_sensitive_text
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.skill_learning.tools import SkillTools, load_skill_catalog
from mindroom.skill_learning.transcript import build_session_digest, build_standing_context_index, unreviewed_runs
from mindroom.tool_system.skills import SkillsToolkit
from mindroom.tool_system.tool_schema import validated_entrypoint
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_loop.model_loop import LoopState, RequestDecision
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider
    from mindroom.skill_learning.tools import ReviewProgress, SkillCatalog
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["review_conversation"]

logger = get_logger(__name__)


class _TriageDecision(BaseModel):
    """A proposed rule for the editor to verify, or a decision not to review."""

    decision: Literal["NO_OP", "UPDATE"]
    target_skill: str | None
    category: Literal["none", "B1_preference_workflow", "B2_non_inferable_trap"]
    evidence_quote: str
    proposed_rule: str


def _replay_model_name(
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
    catalog: SkillCatalog,
) -> PreparedTools:
    # Reuse the chat schemas, but never their runtime, job or confirmation middleware.
    (read,) = adapt_toolkit(catalog.skills or SkillsToolkit({}, workspace_roots={})).functions
    (manage,) = adapt_toolkit(SkillManageTools(agent_name, config, runtime_paths, tools.skills_root)).functions
    return PreparedTools(
        functions={
            "skill": replace(read, entrypoint=validated_entrypoint(tools.skill)),
            "skill_manage": replace(manage, entrypoint=validated_entrypoint(tools.skill_manage)),
        },
    )


async def _triage(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    identity: ToolExecutionIdentity | None,
    owner: HelperUsageOwner,
    evidence: str,
) -> _TriageDecision | None:
    try:
        model = provider_registry.build_model_provider(
            config,
            runtime_paths,
            model_name,
            execution_identity=identity,
            purpose="memory",
        )
        result = await complete_prompt(
            model,
            evidence,
            instructions=(config.get_prompt("SKILL_TRIAGE_PROMPT"),),
            schema=_TriageDecision,
            overrides=RequestOverrides(wait_for_connectivity=False),
        )
        await record_helper_usage(
            result.usage,
            owner=owner,
            kind="skill_learning",
            requester_id=identity.requester_id if identity is not None else None,
        )
    except Exception:
        logger.exception("Skill review triage failed")
        return None
    decision = result.content
    return decision if isinstance(decision, _TriageDecision) and decision.decision == "UPDATE" else None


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


def _review_hooks(config: Config, model: ModelProvider, model_name: str, metrics: RunMetrics, limit: int) -> LoopHooks:
    spent = last_reported = last_estimate = 0

    async def within_budget(state: LoopState) -> RequestDecision:
        nonlocal spent, last_reported, last_estimate
        reported = _context_tokens(config, model, model_name, metrics)
        # Charge an estimate for requests whose provider omitted input usage.
        spent += (reported - last_reported) or last_estimate
        last_reported = reported
        last_estimate = model.request_tokens(state.request())
        if spent + last_estimate <= limit:
            return SendRequest()
        logger.info("Skill review reached its input budget", budget_tokens=limit, spent_tokens=spent)
        return EndRun()

    output_limit = OutputLimitPolicy()
    return LoopHooks(
        before_request=(within_budget,),
        answer_tool_calls=output_limit.answer_tool_calls,
        retry_empty_output=output_limit.retry_empty_output,
    )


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
    after_run_id: str | None = None,
) -> None:
    """Review the conversation since its watermark, recording each skill write as it lands."""
    storage = partial(create_session_storage, agent_name, config, runtime_paths, execution_identity=identity)

    def digest() -> str | None:
        session = storage().load_session(session_id)
        if session is None or not (runs := unreviewed_runs(session, after_run_id=after_run_id)):
            return None
        summary = session.summary.text if session.summary is not None else None
        return build_session_digest(runs, summary=summary)

    transcript = await asyncio.to_thread(digest)
    if transcript is None:
        return
    standing = await asyncio.to_thread(build_standing_context_index, config, skills_root.parent, agent_name)
    catalog = await asyncio.to_thread(load_skill_catalog, config, runtime_paths, agent_name, skills_root)
    names = "\n".join(
        f"- {entry.name} ({entry.owner}): {entry.description}"
        for entry in sorted(catalog.entries.values(), key=lambda item: item.name)
    )
    evidence = (
        f"Session digest:\n{transcript}\n\nStanding context index:\n{standing or '(none)'}"
        f"\n\nSkill catalog:\n{redact_sensitive_text(names, max_length=12_000) or '(none)'}"
    )
    settings = config.agents[agent_name].skill_learning
    owner = HelperUsageOwner(storage_factory=storage, session_id=session_id)
    if settings.triage_model is not None:
        hypothesis = await _triage(config, runtime_paths, settings.triage_model, identity, owner, evidence)
        if hypothesis is None:
            return
        evidence += "\n\nUnverified Stage 1 hypothesis:\n" + redact_sensitive_text(
            (
                f"Category: {hypothesis.category}\nTarget: {hypothesis.target_skill or '(none)'}"
                f"\nEvidence quote: {hypothesis.evidence_quote}\nProposed rule: {hypothesis.proposed_rule}"
            ),
            max_length=1_000,
        )

    model_name = _replay_model_name(config, runtime_paths, agent_name, identity)
    model = provider_registry.build_model_provider(
        config,
        runtime_paths,
        model_name,
        execution_identity=identity,
        purpose="memory",
    )
    limit = settings.max_input_tokens
    if (window := config.models[model_name].context_window) is not None:
        limit = min(limit, int(window * 0.75))
    tools = SkillTools(skills_root, dict(catalog.entries), catalog.reserved_names, progress, configured=catalog.skills)
    messages = [
        Message(role="system", content=config.get_prompt("SKILL_REVIEW_PROMPT")),
        Message(role="user", content=evidence),
    ]
    initial_messages = len(messages)
    metrics = RunMetrics()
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
            _review_tools(config, runtime_paths, agent_name, tools, catalog),
            record=record,
            run=RunContext(run_id=record.run_id, session=UnstoredSession(session_id)),
            hooks=_review_hooks(config, model, model_name, metrics, limit),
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
