"""Tests for concurrent prompt preparation."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest

import mindroom.pre_model_preparation as pre_model_preparation_module
from mindroom.memory.functions import MemoryPromptParts
from mindroom.pre_model_preparation import build_agent_off_loop, prepare_prompt_branches
from mindroom.reply_turn.inbox import InboxResponses
from mindroom.runtime_shutdown import ORDERLY_SHUTDOWN
from mindroom.turn_model import TurnModel

_RUNTIME_MODEL = TurnModel(model_name="default", requested_model_name="default", context_window=None, overridden=False)


@pytest.mark.asyncio
async def test_subagent_builds_do_not_block_a_chat_reply_build() -> None:
    """A chat reply can build while all four subagent build threads are busy."""
    started: asyncio.Queue[None] = asyncio.Queue()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def blocked_build() -> tuple[TurnModel, MagicMock]:
        loop.call_soon_threadsafe(started.put_nowait, None)
        assert release.wait(10)
        return _RUNTIME_MODEL, MagicMock()

    async def memory() -> MemoryPromptParts:
        return MemoryPromptParts()

    children = [
        asyncio.create_task(
            prepare_prompt_branches(
                prepare_memory=memory,
                build_agent=blocked_build,
                agent_name="child",
                pipeline_timing=None,
                subagent=True,
            ),
        )
        for _ in range(4)
    ]
    try:
        async with asyncio.timeout(5):
            for _ in children:
                await started.get()
            model, _ = await build_agent_off_loop(lambda: (_RUNTIME_MODEL, MagicMock()), agent_name="chat")
            assert model is _RUNTIME_MODEL
    finally:
        release.set()
        await asyncio.gather(*children)


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_branch", ["memory", "agent", "both", "memory_cancelled"])
async def test_prepare_prompt_branches_propagates_failure_directly(
    monkeypatch: pytest.MonkeyPatch,
    failing_branch: str,
) -> None:
    """Either branch failure keeps its original exception and memory-first precedence."""
    rendezvous = threading.Barrier(2)
    memory_error = (
        asyncio.CancelledError("memory cancelled")
        if failing_branch == "memory_cancelled"
        else RuntimeError("memory failed")
    )
    agent_error = RuntimeError("agent failed")
    build = MagicMock()
    test_logger = MagicMock()

    async def memory_branch() -> MemoryPromptParts:
        await asyncio.to_thread(rendezvous.wait, 5.0)
        if failing_branch in {"memory", "both", "memory_cancelled"}:
            raise memory_error
        return MemoryPromptParts()

    def agent_branch() -> tuple[TurnModel, MagicMock]:
        rendezvous.wait(5.0)
        if failing_branch in {"agent", "both"}:
            raise agent_error
        return _RUNTIME_MODEL, build

    monkeypatch.setattr(pre_model_preparation_module, "logger", test_logger)

    expected_error_type = asyncio.CancelledError if failing_branch == "memory_cancelled" else RuntimeError
    with pytest.raises(expected_error_type) as raised:
        await prepare_prompt_branches(
            prepare_memory=memory_branch,
            build_agent=agent_branch,
            agent_name="general",
            pipeline_timing=None,
        )

    expected_error = agent_error if failing_branch == "agent" else memory_error
    assert raised.value is expected_error
    if failing_branch == "both":
        test_logger.error.assert_called_once()
    else:
        test_logger.error.assert_not_called()


@pytest.mark.asyncio
async def test_prepare_prompt_branches_memory_failure_joins_agent_sibling() -> None:
    """Memory failure waits for the uninterruptible construction before it propagates."""
    agent_started = threading.Event()
    agent_release = threading.Event()
    agent_finished = threading.Event()
    memory_failed = asyncio.Event()
    memory_error = RuntimeError("memory failed")

    async def failed_memory() -> MemoryPromptParts:
        assert await asyncio.to_thread(agent_started.wait, 5.0)
        memory_failed.set()
        raise memory_error

    def blocked_agent() -> tuple[TurnModel, MagicMock]:
        agent_started.set()
        if not agent_release.wait(5.0):
            msg = "timed out waiting to release agent construction"
            raise TimeoutError(msg)
        agent_finished.set()
        return _RUNTIME_MODEL, MagicMock()

    prepare_task = asyncio.create_task(
        prepare_prompt_branches(
            prepare_memory=failed_memory,
            build_agent=blocked_agent,
            agent_name="general",
            pipeline_timing=None,
        ),
    )
    try:
        await asyncio.wait_for(memory_failed.wait(), timeout=1.0)
        await asyncio.sleep(0)
        assert not prepare_task.done()
        agent_release.set()
        with pytest.raises(RuntimeError) as raised:
            await prepare_task
    finally:
        agent_release.set()

    assert raised.value is memory_error
    assert agent_finished.is_set()


@pytest.mark.asyncio
async def test_prepare_prompt_branches_cancellation_discards_queued_agent_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation removes a build that never acquired its dedicated worker."""
    worker_started = threading.Event()
    worker_release = threading.Event()
    memory_started = asyncio.Event()
    agent_started = threading.Event()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test_agent_build")

    def occupy_worker() -> None:
        worker_started.set()
        assert worker_release.wait(5.0)

    blocker = executor.submit(occupy_worker)
    assert await asyncio.to_thread(worker_started.wait, 1.0)
    monkeypatch.setattr(pre_model_preparation_module, "_AGENT_BUILD_EXECUTOR", executor)

    async def blocked_memory() -> MemoryPromptParts:
        memory_started.set()
        await asyncio.Event().wait()
        raise AssertionError

    def queued_agent() -> tuple[TurnModel, MagicMock]:
        agent_started.set()
        return _RUNTIME_MODEL, MagicMock()

    prepare_task = asyncio.create_task(
        prepare_prompt_branches(
            prepare_memory=blocked_memory,
            build_agent=queued_agent,
            agent_name="general",
            pipeline_timing=None,
        ),
    )
    try:
        await asyncio.wait_for(memory_started.wait(), timeout=1.0)
        await asyncio.sleep(0)
        assert not agent_started.is_set()

        prepare_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(prepare_task, timeout=0.5)
        assert not agent_started.is_set()
    finally:
        worker_release.set()
        await asyncio.to_thread(blocker.result, 1.0)
        executor.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_outcome", ["pending", "finished", "fails", "cancelled"])
async def test_prepare_prompt_branches_cancellation_settles_agent_build(  # noqa: C901, PLR0915
    monkeypatch: pytest.MonkeyPatch,
    agent_outcome: str,
) -> None:
    """Cancellation drains construction without leaking tasks, and logs a build that failed after it."""
    memory_started = asyncio.Event()
    memory_cleaned = asyncio.Event()
    agent_started = threading.Event()
    agent_release = threading.Event()
    agent_finished = threading.Event()
    test_logger = MagicMock()

    async def blocked_memory() -> MemoryPromptParts:
        memory_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            memory_cleaned.set()

    def blocked_agent() -> tuple[TurnModel, MagicMock]:
        agent_started.set()
        if agent_outcome == "finished":
            agent_finished.set()
            return _RUNTIME_MODEL, MagicMock()
        if not agent_release.wait(5.0):
            msg = "timed out waiting to release cancelled agent construction"
            raise TimeoutError(msg)
        agent_finished.set()
        if agent_outcome == "fails":
            msg = "agent failed after cancellation"
            raise RuntimeError(msg)
        if agent_outcome == "cancelled":
            raise asyncio.CancelledError
        return _RUNTIME_MODEL, MagicMock()

    monkeypatch.setattr(pre_model_preparation_module, "logger", test_logger)

    baseline_tasks = set(asyncio.all_tasks())
    prepare_task = asyncio.create_task(
        prepare_prompt_branches(
            prepare_memory=blocked_memory,
            build_agent=blocked_agent,
            agent_name="general",
            pipeline_timing=None,
        ),
    )
    try:
        await asyncio.wait_for(memory_started.wait(), timeout=1.0)
        assert await asyncio.to_thread(agent_started.wait, 1.0)
        if agent_outcome == "finished":
            assert await asyncio.to_thread(agent_finished.wait, 1.0)
        prepare_task.cancel()
        await asyncio.wait_for(memory_cleaned.wait(), timeout=1.0)
        await asyncio.sleep(0)
        if agent_outcome != "finished":
            assert not prepare_task.done()
        if agent_outcome == "pending":
            prepare_task.cancel()
            await asyncio.sleep(0)
            assert not prepare_task.done()

        agent_release.set()
        with pytest.raises(asyncio.CancelledError):
            await prepare_task
    finally:
        agent_release.set()

    assert agent_finished.is_set()
    if agent_outcome == "fails":
        test_logger.error.assert_called_once()
    else:
        test_logger.error.assert_not_called()
    await asyncio.sleep(0)
    leaked_tasks = {task for task in asyncio.all_tasks() - baseline_tasks if not task.done()}
    assert leaked_tasks == set()


@pytest.mark.asyncio
async def test_blocked_agent_build_exposes_fixed_response_shutdown_phase() -> None:
    """A retained response owner identifies its real blocked preparation phase."""
    agent_started = threading.Event()
    agent_release = threading.Event()
    inbox = InboxResponses(
        logger=MagicMock(),
        replies=MagicMock(),
        retry_approval_sources=MagicMock(),
        runtime=MagicMock(),
    )

    async def prepared_memory() -> MemoryPromptParts:
        return MemoryPromptParts()

    def blocked_agent() -> tuple[TurnModel, MagicMock]:
        agent_started.set()
        if not agent_release.wait(5.0):
            msg = "timed out waiting to release diagnostic agent construction"
            raise TimeoutError(msg)
        return _RUNTIME_MODEL, MagicMock()

    async def blocked_response() -> None:
        await prepare_prompt_branches(
            prepare_memory=prepared_memory,
            build_agent=blocked_agent,
            agent_name="general",
            pipeline_timing=None,
        )

    response_task = inbox.track_inbox_response(
        blocked_response(),
        name="test_blocked_agent_build_shutdown_phase",
        recovery_proof_ready=lambda: True,
        room_id="!room:example.org",
    )
    try:
        assert await asyncio.to_thread(agent_started.wait, 1.0)
        inbox.begin_process_shutdown()
        await asyncio.sleep(0)

        assert not response_task.done()
        assert inbox.pending_response_phase_counts == {"agent_preparation": 1}
    finally:
        agent_release.set()

    assert await inbox.drain_inbox_responses(
        cancel_after_seconds=0.1,
        shutdown_intent=ORDERLY_SHUTDOWN,
    )
    await asyncio.gather(response_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_cancelled_off_loop_build_finishes_before_the_cancellation_propagates() -> None:
    """A reply cancelled while its agent builds without memory preparation waits for the started build to return."""
    agent_started = threading.Event()
    agent_release = threading.Event()
    agent_finished = threading.Event()

    def blocked_agent() -> tuple[TurnModel, MagicMock]:
        agent_started.set()
        if not agent_release.wait(5.0):
            msg = "timed out waiting to release cancelled agent construction"
            raise TimeoutError(msg)
        agent_finished.set()
        return _RUNTIME_MODEL, MagicMock()

    build_task = asyncio.create_task(build_agent_off_loop(blocked_agent, agent_name="general"))
    try:
        assert await asyncio.to_thread(agent_started.wait, 1.0)
        build_task.cancel()
        await asyncio.sleep(0)
        assert not build_task.done()

        agent_release.set()
        with pytest.raises(asyncio.CancelledError):
            await build_task
    finally:
        agent_release.set()

    assert agent_finished.is_set()
