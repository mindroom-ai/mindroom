"""What a team run is built from: the leader, as the agent the loop runs, and the members it works."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Any

    from mindroom.agent_loop.model_loop import LoopHooks
    from mindroom.agent_loop.spec import AgentSpec
    from mindroom.llm.provider import ModelRequest
    from mindroom.tool_system.toolkit_run_state import InitialToolkitState


class TeamMode(StrEnum):
    """How the leader works its members; the values are the configured ``teams.<name>.mode`` strings.

    In coordinate mode the leader hands sub-tasks to chosen members one call at a time; in collaborate mode one
    call puts the same task to every member.
    """

    COORDINATE = "coordinate"
    COLLABORATE = "collaborate"


@dataclass(frozen=True, slots=True, kw_only=True)
class MemberBuild:
    """One built member as its runs in one team use it: its agent with this turn's system messages, and run settings.

    ``new_hooks`` builds the hooks of one run of this member; a run takes its hooks only through ``hooks(run_id)``,
    which keeps them across the run's continuations in this team. ``request_template`` applies to every run and resume.
    ``toolkit_owners`` names the authored toolkit of each function the member offers, keyed ``(member id, function)``,
    which approvals check (``tool_owners_by_agent``).
    """

    spec: AgentSpec
    new_hooks: Callable[[], LoopHooks]
    request_template: ModelRequest
    toolkit_owners: Mapping[tuple[str, str], str]
    # The hooks of each run of this member, by run id. It is an ``__init__`` field so that ``replace`` carries it
    # over: ``replace`` passes on only ``__init__`` fields, so a copy would otherwise build new hooks for a run.
    _hooks_by_run: dict[str, LoopHooks] = field(default_factory=dict, repr=False, compare=False)

    def hooks(self, run_id: str) -> LoopHooks:
        """Return the hooks of the member's run ``run_id``, built when this team first runs or resumes that run.

        A hook such as the output-limit count or mid-turn compaction keeps state for the run it serves, so a run
        continued after its delegations keeps that state and a new run starts with its own. An approval resume
        builds its team again, so the run it resumes starts with new hooks, as an agent's approval resume does.
        """
        hooks = self._hooks_by_run.get(run_id)
        if hooks is None:
            hooks = self._hooks_by_run[run_id] = self.new_hooks()
        return hooks


@dataclass(slots=True, kw_only=True, eq=False)
class TeamMember:
    """One member of the team one turn or approval resume builds: what the leader reads of it, and its build.

    ``id`` is the member id the leader delegates to and the stored ``agent_id``, ``name`` the roster name and stored
    ``agent_name``, and ``role`` the member's authored role, which the leader's roster shows; all three come from
    config, so the leader's prompt needs no member built. ``build`` builds the member for this team, blocking; the
    first delegation builds it and later delegations reuse it. Resuming a paused run isolates its checkpoint restore
    on a separate build when needed. An unused member is never built.
    """

    id: str
    name: str
    role: str
    build: Callable[[], MemberBuild] = field(repr=False)
    built: MemberBuild | None = field(default=None, init=False, repr=False)
    _building: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    _toolkit_state: InitialToolkitState | None = field(default=None, init=False, repr=False)
    _active_runs: int = field(default=0, init=False, repr=False)

    def record_toolkit_state(self, state: InitialToolkitState | None) -> None:
        """Record pre-close state, letting a refusal win across runs of this member."""
        if state is not None:
            self._toolkit_state = self._toolkit_state.merge(state) if self._toolkit_state is not None else state

    def set_restored_state(self, state: InitialToolkitState) -> None:
        """Restore saved state now if already built, or defer to the member's next delegation."""
        self._toolkit_state = state
        if self.built is not None and self._active_runs == 0:
            state.restore(self.built.spec.toolkit_checkpoints)

    def snapshot_reusable_state(self) -> dict[str, Any] | None:
        """Return toolkit snapshots and refusals for the team's durable checkpoint."""
        return None if self._toolkit_state is None else self._toolkit_state.durable_states()

    def capture_continuation_state(self) -> InitialToolkitState | None:
        """Carry the member's state or refusal to the next attempt."""
        return self._toolkit_state

    async def _build_initial(self) -> MemberBuild:
        built = await run_blocking_until_complete(self.build)
        if self._toolkit_state is not None:
            self._toolkit_state.restore(built.spec.toolkit_checkpoints)
        self.built = built
        return built

    async def ensure_built(self) -> MemberBuild:
        """Return the cached build, building off the event loop if needed for approval checks."""
        async with self._building:
            return self.built if self.built is not None else await self._build_initial()

    async def acquire_run_build(self) -> MemberBuild:
        """Share the cached build, restoring pre-close state only before the first active run."""
        async with self._building:
            built = self.built
            if built is None:
                built = await self._build_initial()
            elif self._active_runs == 0 and self._toolkit_state is not None:
                self._toolkit_state.restore(built.spec.toolkit_checkpoints)
            self._active_runs += 1
            return built

    def release_run_build(self) -> None:
        """Release one ordinary delegation after its toolkits have closed."""
        self._active_runs -= 1
        assert self._active_runs >= 0

    def adopt_resumed_build(self, build: MemberBuild) -> None:
        """Keep the resumed toolkit instances for later ordinary delegations."""
        self.built = build

    async def build_for_resume(self, built: MemberBuild) -> MemberBuild:
        """Isolate each checkpoint restore from other runs without resetting the resumed run's hooks."""
        if not built.spec.toolkit_checkpoints:
            return built
        async with self._building:
            resumed = await run_blocking_until_complete(self.build)
        # The per-run hooks hold no toolkit references.
        return replace(resumed, _hooks_by_run=built._hooks_by_run)


@dataclass(frozen=True, slots=True, kw_only=True)
class TeamSpec:
    """One team as the leader loop runs it: the leader, which works its ``members`` as ``mode`` says.

    ``leader.id`` is the team's id, stored on every team run as ``team_id``; ``leader.name`` is the team's label, which
    no run stores. ``leader.system_messages`` are the rendered leader prompt (``prompt.render_leader_system_messages``);
    ``leader.toolkits`` are the leader's own tools, to which each run adds the delegation tool for ``mode``;
    ``leader.max_tool_calls_per_turn`` bounds the leader's calls, delegations included.
    """

    leader: AgentSpec
    mode: TeamMode
    members: tuple[TeamMember, ...]

    def tool_owners(self) -> dict[tuple[str, str], str]:
        """Return the authored toolkit of each function the built members offer, keyed ``(member id, function)``.

        A member's first delegation builds it, or a saved approval builds it before resuming its paused run.
        """
        return {
            key: toolkit
            for member in self.members
            if member.built is not None
            for key, toolkit in member.built.toolkit_owners.items()
        }


__all__ = [
    "MemberBuild",
    "TeamMember",
    "TeamMode",
    "TeamSpec",
]
