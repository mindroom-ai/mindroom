"""A workflow harness with approvals backed by the real durable job journal."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest_asyncio

from mindroom.approval import manager as approval_manager
from mindroom.config.models import ModelPricing
from mindroom.delegation.background import delegation_child
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.state import (
    child_card_id,
)
from mindroom.event_journal.approval_calls import CallKey, tool_job_run_id
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.opening import _event_journal_sqlite_path
from mindroom.workflow_runs import engine as engine_module
from tests.tool_job_helpers import (
    _JOB_CARD_PRINCIPAL,
    FakeApprovalTransport,
    job_card_decision,
    reserve_job_card,
)
from tests.workflow_helpers import (
    WorkflowStack,
    workflow_stack,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import pytest

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
    from mindroom.llm.runs import RunRecord
    from mindroom.workflow_runs.models import WorkflowNode


@dataclass
class WorkflowApprovalCards:
    """Stand in for the approval manager over the stack's real journal: a card is one saved call, and so is its decision.

    What a person decided is read from the journal, so it survives a restart as it does in production; `asked` holds
    every request for a card, also one for a call whose card is open already, which reserves nothing more.
    """

    stack: WorkflowStack
    asked: list[str] = field(default_factory=list)
    posted: list[str] = field(default_factory=list)
    """The cards in the room, by the child's call: a call that has its card gets no second one."""
    transport: FakeApprovalTransport = field(default_factory=FakeApprovalTransport)

    async def request_background_approval(
        self,
        *,
        origin: BackgroundScriptToolOrigin,
        tool_name: str,
        **_options: object,
    ) -> BackgroundApprovalDecision:
        """Wait for a decision on the existing or newly reserved approval card."""
        await reserve_job_card(self.stack.jobs.journal, origin.run_id, origin.call_id, tool_name=tool_name)
        call_id = origin.call_id.rpartition(":")[2]
        self.asked.append(call_id)
        if call_id not in self.posted:
            self.posted.append(call_id)
        while (decision := await job_card_decision(self.stack.jobs.journal, origin.run_id, origin.call_id)) is None:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        return decision

    def _call(self, call_id: str) -> tuple[str, str]:
        job = self.stack.node_job("@0")
        return tool_job_run_id(job.job_id), child_card_id(delegation_child(job).delegation_id, call_id)

    async def decide(self, call_id: str, status: str = "approved") -> None:
        """Answer the open card of the child's call *call_id*, as the requester's click does."""
        approvals = self.stack.jobs.journal.principal(_JOB_CARD_PRINCIPAL).approvals
        recorded = await approvals.resolve_approval_call(
            CallKey.detached(*self._call(call_id)),
            requested_status=status,  # type: ignore[arg-type]
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by=self.stack.context.requester_id),
        )
        assert recorded.recorded

    async def settle_pending_background_approvals(self, run_id: str, *, reason: str) -> int:
        """Deny the cards of one job that are still open, as the approval manager does."""
        approvals = self.stack.jobs.journal.principal(_JOB_CARD_PRINCIPAL).approvals
        return len(await approvals.deny_pending_detached_calls(owner_id=run_id, reason=reason))

    def saved(self) -> dict[str, tuple[int, str | None]]:
        """Return every card the journal holds, by the child's call: when it expires and how it was decided."""
        path = _event_journal_sqlite_path(self.stack.context.runtime_paths.storage_root)
        with closing(sqlite3.connect(path)) as journal:
            rows = journal.execute("SELECT tool_call_id, expires_at_ns, decision FROM approval_calls").fetchall()
        return {str(call_id).rpartition(":")[2]: (expires, decision) for call_id, expires, decision in rows}

    async def decision(self, call_id: str) -> str | None:
        """Return what the journal holds for the card of the child's call *call_id*; None while it is open."""
        decided = await job_card_decision(self.stack.jobs.journal, *self._call(call_id))
        return None if decided is None else decided.status


@pytest_asyncio.fixture(name="gated")
async def workflow_approval_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """The harness with the real job runtime and scripted agents; `append` asks for an approval, on `stack.cards`."""
    with workflow_stack(
        tmp_path,
        extra_tools=("workflow",),
        other_agents=("helper",),
        delegate_to=("helper",),
        pricing=ModelPricing(input=1, output=2),
    ) as stack:
        monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
        stack.continues = lambda job: job.kind == "delegation"
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        stack.cards = WorkflowApprovalCards(stack)  # type: ignore[attr-defined]
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: stack.cards)  # type: ignore[attr-defined]
        yield stack
        await stack.close()


def workflow_node(stack: WorkflowStack, key: str = "@0") -> WorkflowNode:
    """Read the node of the approval test's active workflow."""
    node = stack.store.get_node(stack.run_id, key)
    assert node is not None
    return node


async def paused_run(stack: WorkflowStack) -> RunRecord | None:
    """Return the run the agent's job names, as the child's own storage holds it."""
    child = delegation_child(stack.node_job("@0"))
    return await read_child_run(child, stack.context.config, stack.context.runtime_paths)
