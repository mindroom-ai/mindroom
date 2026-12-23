"""Scope job visibility, cancellation and conversation state."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig
from mindroom.orchestration.tool_job_runtime import _is_subagent_job
from mindroom.tool_jobs.client_cancel import JobCancelRequest, cancel_jobs_command, cancel_room_jobs, conversation_jobs
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import _has_working_jobs_for_conversation
from mindroom.tool_jobs.publication import JobStatePublisher, _jobs_state_content
from mindroom.tool_jobs.runtime import BackgroundOutcome, is_scope_member_job
from tests.fakes.scripted_model import Await, answer
from tests.test_background_subagent_behavior import _Conversation, _delegate, _held_child
from tests.test_tool_job_client_cancel import _cancel_event, _command_runtime
from tests.test_tool_job_publication import _bot
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    answer_of,
    job_coordinator,
    job_owner,
    start_job,
    tool_job_runtime,
    wait_for_status,
)

if TYPE_CHECKING:
    from pathlib import Path

_SCOPE = {"coord_scope_id": "my-scope"}
pytestmark = pytest.mark.asyncio


async def test_scope_member_jobs_change_state_but_are_not_reported(tmp_path: Path) -> None:
    """Only the scope reports its members, but their live work and approvals count in the conversation."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    assert owner.room_id is not None
    assert owner.requester_id is not None
    key = ConversationKey(owner.recipient, owner.room_id, owner.resolved_thread_id, owner.requester_id, False)
    approval, finish = asyncio.Event(), asyncio.Event()
    waiting = True
    checked: list[ConversationKey] = []

    async def checker(conversation: ConversationKey) -> bool:
        assert not runtime._lock.locked()
        checked.append(conversation)
        return waiting

    async def run_member() -> BackgroundOutcome:
        await approval.wait()
        await runtime.set_awaiting_approval("deep", awaiting=True)
        await finish.wait()
        return BackgroundOutcome("completed", "Member finished")

    async def run_shallow() -> BackgroundOutcome:
        await finish.wait()
        return BackgroundOutcome("completed", "Owner finished")

    try:
        await start_job(
            runtime,
            "deep",
            owner=owner,
            depth=2,
            tool_name="member",
            kind="delegation",
            adapter={**_SCOPE, "child": {"delegation_id": "deep"}},
            operation=run_member,
        )
        await runtime.record_parent_update(
            "deep",
            delegation_id="deep",
            message="Need input",
            attachment_ids=(),
            kind="blocker",
        )
        assert not runtime.blocker_follow_up_candidate_keys()
        await start_job(runtime, "top", owner=owner, depth=0, tool_name="owner", adapter=_SCOPE, operation=run_shallow)
        assert await _has_working_jobs_for_conversation(runtime, key)
        runtime.set_waiting_scope_checker(checker)
        assert await runtime.conversation_state(key) == "working"
        assert conversation_jobs(runtime, room_id=key.room_id, thread_id=key.thread_id) == []
        assert _jobs_state_content(runtime.live_jobs()) == {"jobs": [], "total": 0}
        assert await runtime.active_job_count(key) == 0
        assert not await runtime.list_jobs(owner=owner, depth=0)
        approval.set()
        await wait_for_status(runtime, "deep", "awaiting_approval")
        assert await runtime.conversation_state(key) == "needs_you"
        assert not await _has_working_jobs_for_conversation(runtime, key)
        assert checked == []
        finish.set()
        for job_id in ("deep", "top"):
            await wait_for_status(runtime, job_id, "completed")
        scope_state = await runtime.conversation_working_state(key)
        assert await runtime.conversation_state(key) == "waiting"
        assert not scope_state.ended_jobs
        assert checked == [key]
        assert not await _has_working_jobs_for_conversation(runtime, key)
        assert not runtime.follow_up_candidate_revisions()
        assert not await runtime.ended_jobs(key)
        assert not runtime.ended_rooms()
        waiting = False
        assert await runtime.conversation_state(key) == "idle"
    finally:
        await runtime.shutdown()


async def test_unread_jobs_do_not_hide_a_waiting_scope(tmp_path: Path) -> None:
    """An ordinary ended job does not suppress Waiting, and can still cause its own follow-up."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    assert owner.room_id is not None
    assert owner.requester_id is not None
    key = ConversationKey(owner.recipient, owner.room_id, owner.resolved_thread_id, owner.requester_id, False)

    async def checker(conversation: ConversationKey) -> bool:
        assert conversation == key
        assert not runtime._lock.locked()
        return True

    async def result() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "Result is ready")

    try:
        await start_job(runtime, "public", owner=owner, depth=0, tool_name="work", adapter={}, operation=result)
        await wait_for_status(runtime, "public", "completed")
        runtime.set_waiting_scope_checker(checker)
        state = await runtime.conversation_working_state(key)
        assert await runtime.conversation_state(key) == "waiting"
        assert [job.job_id for job in state.ended_jobs] == ["public"]
        assert await _has_working_jobs_for_conversation(runtime, key)
    finally:
        await runtime.shutdown()


async def test_push_check_does_not_read_waiting_scope(tmp_path: Path) -> None:
    """An ordinary reply can decide to push even when the scope store is unavailable."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    assert owner.room_id is not None
    assert owner.requester_id is not None
    key = ConversationKey(owner.recipient, owner.room_id, owner.resolved_thread_id, owner.requester_id, False)

    async def checker(_key: ConversationKey) -> bool:
        msg = "scope store unavailable"
        raise RuntimeError(msg)

    try:
        runtime.set_waiting_scope_checker(checker)
        assert not await _has_working_jobs_for_conversation(runtime, key)
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("route", ["command", "event", "leave", "stop"])
async def test_bulk_cancellation_reaches_hidden_scope_members(tmp_path: Path, route: str) -> None:
    """All four ways of stopping a conversation's work still reach a scope member."""
    runtime = await _command_runtime(tmp_path)
    owner = replace(job_owner(), agent_name="agent_a")
    assert owner.room_id is not None

    async def block() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    try:
        await start_job(
            runtime,
            "member",
            owner=owner,
            depth=1,
            tool_name="work",
            adapter=_SCOPE,
            operation=block,
            reply_id="reply",
        )
        if route == "command":
            message = await cancel_jobs_command(
                runtime,
                room_id=owner.room_id,
                request=JobCancelRequest(None, None),
                may_cancel=lambda _job: True,
            )
            assert message == "Cancelling coordination work."
        elif route == "event":
            await _cancel_event(tmp_path, {"all": True})
        elif route == "leave":
            await cancel_room_jobs(runtime, agent_name=owner.recipient, room_id=owner.room_id)
        else:
            await start_job(
                runtime,
                "ordinary",
                owner=owner,
                depth=0,
                tool_name="run_subagent",
                kind="delegation",
                adapter={"child": {"delegation_id": "ordinary"}},
                operation=block,
                reply_id="reply",
            )
            async with asyncio.timeout(JOB_TEST_TIMEOUT):
                await runtime.cancel_stopped_reply("reply")
                await wait_for_status(runtime, "ordinary", "running")
        await asyncio.wait_for(wait_for_status(runtime, "member", "cancelled"), JOB_TEST_TIMEOUT)
    finally:
        await runtime.shutdown()


async def test_restarted_scope_member_stays_internal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A restarted subagent is still owned and reported by its scope when it runs and finishes."""
    started, held = _held_child()
    continued, finish = asyncio.Event(), asyncio.Event()

    async def resumed() -> None:
        continued.set()
        await finish.wait()

    conversation = _Conversation(tmp_path, monkeypatch)
    await conversation.open(held, [Await(resumed), *answer("Continued")])
    try:
        record = await conversation.reply(_delegate("first", background_after=0), answer("Parent free"))
        job_id = json.loads(str(answer_of(record, "first").content))["job_id"]
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        await conversation.runtime.save_adapter(job_id, **_SCOPE)
        await conversation.restart()
        await asyncio.wait_for(continued.wait(), JOB_TEST_TIMEOUT)
        job = await conversation.job(job_id)
        assert is_scope_member_job(job)
        owner = job.owner
        assert owner.room_id is not None
        assert owner.requester_id is not None
        key = ConversationKey(owner.recipient, owner.room_id, owner.resolved_thread_id, owner.requester_id, job.silent)
        assert not conversation.runtime.stopped_by_restart(key)
        assert job.adapter["restart_continuations"] == 1
        assert not await conversation.runtime.list_jobs(owner=job.owner, depth=0)
        finish.set()
        await wait_for_status(conversation.runtime, job_id, "completed")
        assert not conversation.runtime.follow_up_candidate_revisions()
        assert not await conversation.runtime.ended_for_owner(job.owner)
    finally:
        finish.set()
        await conversation.close()


async def test_hidden_jobs_do_not_form_publication_groups_or_shutdown_rooms(tmp_path: Path) -> None:
    """A hidden job cannot cause a public jobs-state write, even if jobs are disabled at shutdown."""
    runtime = await tool_job_runtime(tmp_path, continues=_is_subagent_job)
    owner = job_owner()
    bot = _bot(owner.recipient)
    bot.client.rooms = {owner.room_id: MagicMock()}
    coordinator = job_coordinator(tmp_path, runtime, bot)
    coordinator.config_provider = lambda: Config(background_tool_jobs=BackgroundToolJobsConfig(enabled=False))

    async def block() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    try:
        await start_job(
            runtime,
            "member",
            owner=owner,
            depth=1,
            tool_name="delegate",
            kind="delegation",
            adapter={**_SCOPE, "child": {"delegation_id": "member"}},
            operation=block,
        )
        assert JobStatePublisher()._group_jobs(runtime.retained_jobs(), ()) == ({}, set())
        await coordinator.quiesce()
        assert [job.status for job in runtime.retained_jobs()] == ["running"]
        bot.client.room_put_state.assert_not_awaited()
    finally:
        await runtime.shutdown()


async def test_consumed_scope_member_is_not_cold_after_restart(tmp_path: Path) -> None:
    """The scope still owns the outcome of an ended member after it was consumed."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()

    async def finish() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "done")

    try:
        for job_id, adapter in (("member", _SCOPE), ("ordinary", {})):
            await start_job(runtime, job_id, owner=owner, depth=0, tool_name="work", adapter=adapter, operation=finish)
            waited = await runtime.wait(job_id, owner=owner, depth=0)
            await runtime.acknowledge_wait(job_id, waited.claim)
    finally:
        await runtime.shutdown()

    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        member = restored.retained_job("member")
        assert member is not None
        assert member.status == "completed"
        assert member.consumed
        assert restored.retained_job("ordinary") is None
    finally:
        await restored.shutdown()
