"""What an agent run is built from: the agent's identity, model, prompt, and tools, and the run's own identity."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mindroom.tool_system.invocation import ToolCallContext, ToolSearchState

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.history.tool_output_lookup import ToolOutputReader
    from mindroom.history.types import HistoryScope, MidTurnCompactionRequest
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.runs import ToolExecution
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentSpec:
    """One configured agent as the loop runs it.

    ``id`` and ``name`` are stored on every run as ``agent_id`` and ``agent_name``. ``system_messages`` are the rendered
    prompt the loop sends first, the stable part before the turn part (``prompt.render_system_messages``), and empty for
    an agent without one. ``toolkits`` offer each function name once, as the agent's build resolved them
    (``offered_toolkits``). ``functions`` indexes all of them by name in offer order; ``model_functions`` excludes
    nested-only functions. ``max_tool_calls_per_turn`` bounds the tool calls of one run, and with it the model requests.
    ``max_model_calls_per_turn`` caps started model requests directly when the caller does not supply a shared budget.
    """

    id: str
    name: str
    model: ModelProvider
    system_messages: tuple[Message, ...]
    toolkits: tuple[AdaptedToolkit, ...]
    max_tool_calls_per_turn: int | None = None
    max_model_calls_per_turn: int | None = None
    thread_worker_key: str | None = None
    functions: Mapping[str, ToolFunction] = field(init=False, repr=False, compare=False)
    model_functions: Mapping[str, ToolFunction] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Index the functions the toolkits offer by name, refusing a name two of them offer."""
        functions: dict[str, ToolFunction] = {}
        model_functions: dict[str, ToolFunction] = {}
        for toolkit in self.toolkits:
            for function in toolkit.functions:
                if function.name in functions:
                    msg = f"Agent {self.id!r} is offered two functions named {function.name!r}"
                    raise ValueError(msg)
                functions[function.name] = function
                if toolkit.model_visible:
                    model_functions[function.name] = function
        object.__setattr__(self, "functions", functions)
        object.__setattr__(self, "model_functions", model_functions)


@dataclass(frozen=True, slots=True)
class UnstoredSession:
    """The session of a run no store keeps: the id its record and tool calls carry, and the state its tools share.

    Each one starts with its own empty state; the member runs a team run makes with ``replace`` carry the same one,
    so they share the team's state.
    """

    session_id: str
    session_state: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class RunContext:
    """The identity of one run and the state its tools share.

    ``session`` is the session the run belongs to, whose id the run's record and tool calls carry and whose
    ``session_state`` every tool call of the run shares and may change in place: the stored session, which the store
    writes back, or an ``UnstoredSession`` for a run no store keeps. ``parent_run_id`` names the run that started
    this one, as a team run starts its member runs. ``metadata`` is the turn's run metadata, which the run's tool calls
    read; a team run stores it on its record, and an agent run stores only what ``run_agent`` is given, so a member
    run stores none of its team's. ``history_scope`` is the stored conversation a team run and its member runs belong
    to, which tools that address history by scope read; None for an agent's own run, whose scope is its agent's.
    ``model_name`` is the configured model the run resolved, which its tool calls carry; a team's member runs carry
    the leader's. ``compaction_requests`` maps scopes to their queued mid-turn compaction requests.
    Team members share the leader's requests. None means the caller executes tools without a following model loop.
    ``tool_output_reader`` lets the run's tools recall eligible tool results. ``tool_search_state`` deduplicates
    portable search results; a member run gets fresh state when copied from the leader.
    """

    run_id: str
    session: ConversationSession | UnstoredSession
    user_id: str | None = None
    parent_run_id: str | None = None
    metadata: dict[str, Any] | None = None
    history_scope: HistoryScope | None = None
    model_name: str | None = None
    compaction_requests: dict[HistoryScope, MidTurnCompactionRequest] | None = field(default_factory=dict)
    tool_output_reader: ToolOutputReader | None = None
    tool_search_state: ToolSearchState = field(default_factory=ToolSearchState, init=False, repr=False, compare=False)

    @property
    def session_id(self) -> str:
        """Return the id of the run's session."""
        return self.session.session_id

    @property
    def session_state(self) -> dict[str, Any]:
        """Return the state the run's tool calls share, its session's."""
        return self.session.session_state

    def call_context(
        self,
        call_id: str,
        *,
        execution: ToolExecution | None = None,
    ) -> ToolCallContext:
        """Return the context of the call ``call_id`` this run makes, sharing the run's state and scope."""
        return ToolCallContext(
            run_id=self.run_id,
            session_id=self.session_id,
            user_id=self.user_id,
            call_id=call_id,
            session_state=self.session_state,
            metadata=self.metadata or {},
            history_scope=self.history_scope,
            model_name=self.model_name,
            compaction_requests=self.compaction_requests,
            tool_output_reader=self.tool_output_reader,
            tool_search_state=self.tool_search_state,
            human_approved=execution is not None and execution.human_approved,
            approved_worker_digest=execution.approved_worker_digest if execution is not None else None,
            worker_approval_options=execution.worker_approval_options if execution is not None else None,
        )


__all__ = [
    "AgentSpec",
    "RunContext",
    "UnstoredSession",
]
