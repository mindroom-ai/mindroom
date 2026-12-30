"""Response attempt lifecycle helpers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from unittest.mock import AsyncMock, MagicMock

import pytest

from mindroom.cancellation import (
    _SYNC_RESTART_CANCEL_MSG,
    USER_STOP_CANCEL_MSG,
    current_task_is_process_shutdown,
    request_task_cancel,
)
from mindroom.final_delivery import Cancelled
from mindroom.message_target import MessageTarget
from mindroom.reply_turn import attempt as response_attempt_module
from mindroom.reply_turn.attempt import (
    ResponseAttemptDeps,
    ResponseAttemptRequest,
    ResponseAttemptRunner,
    SpanAttempt,
    _forward_cancel_to_attempt_task,
    run_cancellable_span_work,
)
from mindroom.stop import SpanRegistry


@dataclass
class _Span:
    """Records what one attempt tells the reply span that owns it."""

    registered: list[asyncio.Task[None]] = field(default_factory=list)
    stop_buttons: list[str] = field(default_factory=list)
    button_shown: asyncio.Event = field(default_factory=asyncio.Event)
    # The event the reply shows: one it adopted, or the first its attempt sends.
    event_id: str | None = None
    shown: asyncio.Event = field(default_factory=asyncio.Event)
    # How many attempts still wait for the reply to show an event.
    waiting: int = 0

    def attempt(self) -> SpanAttempt:
        return SpanAttempt(
            register=self.registered.append,
            add_stop_button=self._add_stop_button,
            reply_event=self._reply_event,
        )

    def show(self, event_id: str) -> None:
        self.event_id = event_id
        self.shown.set()

    async def _add_stop_button(self, message_id: str) -> None:
        self.stop_buttons.append(message_id)
        self.button_shown.set()

    async def _reply_event(self) -> str | None:
        self.waiting += 1
        try:
            await self.shown.wait()
        finally:
            self.waiting -= 1
        return self.event_id


def _runner(*, show_stop_button: bool = False) -> tuple[ResponseAttemptRunner, _Span]:
    return (
        ResponseAttemptRunner(
            ResponseAttemptDeps(
                client=MagicMock(user_id="@mindroom_agent:localhost"),
                logger=MagicMock(),
                show_stop_button=lambda: show_stop_button,
            ),
        ),
        _Span(),
    )


@pytest.mark.asyncio
async def test_response_attempt_tracks_the_adopted_placeholder_as_the_visible_task() -> None:
    """The attempt runs against the placeholder the turn already put in the room.

    It has no delivery gateway at all, which is the point: the durable outbox
    row is the only thing allowed to make a placeholder visible, so this runner
    cannot add a second one even by mistake.
    """
    target = MessageTarget.resolve("!room:localhost", "$thread", "$reply")
    runner, span = _runner()
    seen_message_ids: list[str | None] = []
    attempt_tasks: list[asyncio.Task[None] | None] = []

    async def response_function(message_id: str | None) -> None:
        seen_message_ids.append(message_id)
        attempt_tasks.append(asyncio.current_task())

    await runner.run(
        ResponseAttemptRequest(
            target=target,
            response_function=response_function,
            span=span.attempt(),
            existing_event_id="$thinking",
        ),
    )

    assert seen_message_ids == ["$thinking"]
    assert span.registered == attempt_tasks
    assert span.stop_buttons == []


@pytest.mark.asyncio
async def test_response_attempt_without_visible_message_registers_its_task_without_a_stop_button() -> None:
    """A reply span can stop an attempt that has no visible message yet, which has no event to carry a Stop button."""
    target = MessageTarget.resolve("!room:localhost", None, "$reply", room_mode=True)
    runner, span = _runner(show_stop_button=True)
    seen_message_ids: list[str | None] = []
    attempt_tasks: list[asyncio.Task[None] | None] = []

    async def response_function(message_id: str | None) -> None:
        seen_message_ids.append(message_id)
        attempt_tasks.append(asyncio.current_task())

    await runner.run(
        ResponseAttemptRequest(
            target=target,
            response_function=response_function,
            span=span.attempt(),
        ),
    )

    assert seen_message_ids == [None]
    assert span.registered == attempt_tasks
    assert span.stop_buttons == []
    # Once its cancellation runs, nothing waits for an event the ended attempt never showed.
    await asyncio.sleep(0)
    assert span.waiting == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("shown_while_running", [True, False])
async def test_response_attempt_adds_the_stop_button_on_the_first_event_its_running_reply_shows(
    monkeypatch: pytest.MonkeyPatch,
    shown_while_running: bool,
) -> None:
    """A reply without a placeholder gets its Stop button on the first event its attempt sends, unless that ended it.

    An approved participation reply shows its first streamed text while its
    attempt still runs; a blocking answer is the reply's first event and the
    attempt's last act, which leaves nothing for a Stop button to stop.
    """
    target = MessageTarget.resolve("!room:localhost", "$thread", "$reply")
    runner, span = _runner(show_stop_button=True)
    monkeypatch.setattr(response_attempt_module, "is_user_online", AsyncMock(return_value=True))

    async def response_function(message_id: str | None) -> None:
        assert message_id is None
        span.show("$first")
        if shown_while_running:
            # The stream goes on after its first event.
            await asyncio.wait_for(span.button_shown.wait(), timeout=5)

    await runner.run(
        ResponseAttemptRequest(
            target=target,
            response_function=response_function,
            span=span.attempt(),
            user_id="@user:localhost",
        ),
    )

    assert span.stop_buttons == (["$first"] if shown_while_running else [])


@pytest.mark.asyncio
async def test_response_attempt_adds_the_reply_stop_button_for_online_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Online users get the reply span's Stop button on the attempt's message."""
    target = MessageTarget.resolve("!room:localhost", "$thread", "$reply")
    runner, span = _runner(show_stop_button=True)
    span.show("$thinking")
    is_user_online = AsyncMock(return_value=True)
    monkeypatch.setattr(response_attempt_module, "is_user_online", is_user_online)

    async def response_function(_message_id: str | None) -> None:
        await asyncio.wait_for(span.button_shown.wait(), timeout=5)

    await runner.run(
        ResponseAttemptRequest(
            target=target,
            response_function=response_function,
            span=span.attempt(),
            existing_event_id="$thinking",
            user_id="@user:localhost",
        ),
    )

    is_user_online.assert_awaited_once_with(runner.deps.client, "@user:localhost")
    assert span.stop_buttons == ["$thinking"]
    runner.deps.logger.info.assert_any_call(
        "Stop button decision",
        message_id="$thinking",
        user_online=True,
        show_button=True,
    )
    runner.deps.logger.info.assert_any_call("Adding stop button", message_id="$thinking")


@pytest.mark.asyncio
async def test_a_stop_button_failure_cancels_the_attempt_before_it_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure recording the Stop button must not leave generation running after its span ends."""
    target = MessageTarget.resolve("!room:localhost", "$thread", "$reply")
    runner, span = _runner(show_stop_button=True)
    span.show("$thinking")
    monkeypatch.setattr(response_attempt_module, "is_user_online", AsyncMock(return_value=True))
    generating = asyncio.Event()
    attempt_tasks: list[asyncio.Task[None] | None] = []

    async def failing_stop_button(_message_id: str) -> None:
        await generating.wait()
        msg = "journal unavailable"
        raise RuntimeError(msg)

    async def response_function(_message_id: str | None) -> None:
        attempt_tasks.append(asyncio.current_task())
        generating.set()
        await asyncio.Event().wait()

    with pytest.raises(RuntimeError, match="journal unavailable"):
        await runner.run(
            ResponseAttemptRequest(
                target=target,
                response_function=response_function,
                span=replace(span.attempt(), add_stop_button=failing_stop_button),
                existing_event_id="$thinking",
                user_id="@user:localhost",
            ),
        )

    (attempt,) = attempt_tasks
    assert attempt is not None
    assert attempt.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("existing_event_id", ["$existing", None])
async def test_outer_cancellation_is_forwarded_to_attempt_task(existing_event_id: str | None) -> None:
    """Cancelling the awaiting chain must cancel the attempt task with the same provenance.

    That holds too while the attempt still waits for its reply's first event.
    """
    target = MessageTarget.resolve("!room:localhost", "$thread", "$reply")
    runner, span = _runner()
    if existing_event_id is not None:
        span.show(existing_event_id)
    inner_started = asyncio.Event()
    inner_cancel_args: list[tuple[object, ...]] = []

    async def response_function(_message_id: str | None) -> None:
        inner_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            inner_cancel_args.append(exc.args)
            raise

    outer = asyncio.create_task(
        runner.run(
            ResponseAttemptRequest(
                target=target,
                response_function=response_function,
                span=span.attempt(),
                existing_event_id=existing_event_id,
            ),
        ),
    )
    await inner_started.wait()
    outer.cancel(msg=_SYNC_RESTART_CANCEL_MSG)

    assert await outer == Cancelled("sync_restart")
    assert inner_cancel_args == [(_SYNC_RESTART_CANCEL_MSG,)]
    assert span.waiting == 0


@pytest.mark.asyncio
async def test_process_shutdown_keeps_outer_attempt_owned_until_child_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Orderly shutdown cannot finish the owned runner while its response child is live."""
    monkeypatch.setattr(response_attempt_module, "_FORWARDED_CANCEL_WAIT_SECONDS", 0.01)
    target = MessageTarget.resolve("!room:localhost", "$thread", "$reply")
    runner, span = _runner()
    child_started = asyncio.Event()
    child_cancelled = asyncio.Event()
    release_child = asyncio.Event()
    child_tasks: list[asyncio.Task[None]] = []
    child_shutdown_markers: list[bool] = []

    async def response_function(_message_id: str | None) -> None:
        child = asyncio.current_task()
        assert child is not None
        child_tasks.append(child)
        child_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            child_shutdown_markers.append(current_task_is_process_shutdown())
            child_cancelled.set()
            await release_child.wait()
            raise

    outer = asyncio.create_task(
        runner.run(
            ResponseAttemptRequest(
                target=target,
                response_function=response_function,
                span=span.attempt(),
                existing_event_id="$existing",
            ),
        ),
    )
    await child_started.wait()
    request_task_cancel(outer, process_shutdown=True)

    try:
        await asyncio.wait_for(child_cancelled.wait(), timeout=1.0)
        await asyncio.sleep(0.02)
        assert child_shutdown_markers == [True]
        assert not outer.done()
        assert span.registered == child_tasks
    finally:
        release_child.set()
        results = await asyncio.gather(outer, *child_tasks, return_exceptions=True)

    assert isinstance(results[0], asyncio.CancelledError)
    assert outer.cancelled()
    runner.deps.logger.warning.assert_called_once()
    assert runner.deps.logger.warning.call_args.kwargs["exc_info"] is False


@pytest.mark.asyncio
async def test_process_shutdown_upgrade_retains_generic_unwind_child() -> None:
    """A second cancellation upgrades child ownership and still propagates interruption."""
    runner, span = _runner()
    started = asyncio.Event()
    unwinding = asyncio.Event()
    upgraded = asyncio.Event()
    release = asyncio.Event()
    flags: list[bool] = []

    async def response_function(_message_id: str | None) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            flags.append(current_task_is_process_shutdown())
            unwinding.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    flags.append(current_task_is_process_shutdown())
                    upgraded.set()
            raise

    outer = asyncio.create_task(
        runner.run(
            ResponseAttemptRequest(
                target=MessageTarget.resolve("!room:localhost", "$thread", "$reply"),
                existing_event_id="$existing",
                response_function=response_function,
                span=span.attempt(),
            ),
        ),
    )
    await started.wait()
    request_task_cancel(outer, cancel_source="sync_restart")
    await unwinding.wait()
    request_task_cancel(outer, process_shutdown=True)
    try:
        await asyncio.wait_for(upgraded.wait(), timeout=0.1)
        assert flags == [False, True]
        assert not outer.done()
    finally:
        release.set()
        results = await asyncio.gather(outer, return_exceptions=True)
    assert isinstance(results[0], asyncio.CancelledError)


@pytest.mark.asyncio
async def test_process_shutdown_during_stop_button_setup_still_owns_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation during presence setup must not orphan the already-started response."""
    target = MessageTarget.resolve("!room:localhost", "$thread", "$reply")
    runner, span = _runner(show_stop_button=True)
    span.show("$existing")
    child_started = asyncio.Event()
    child_cancelled = asyncio.Event()
    presence_started = asyncio.Event()
    release_child = asyncio.Event()
    child_tasks: list[asyncio.Task[None]] = []

    async def response_function(_message_id: str | None) -> None:
        child = asyncio.current_task()
        assert child is not None
        child_tasks.append(child)
        child_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            assert current_task_is_process_shutdown()
            child_cancelled.set()
            await release_child.wait()
            raise

    async def wait_for_presence(*_args: object, **_kwargs: object) -> bool:
        presence_started.set()
        await asyncio.Event().wait()
        return True

    monkeypatch.setattr(response_attempt_module, "is_user_online", wait_for_presence)
    outer = asyncio.create_task(
        runner.run(
            ResponseAttemptRequest(
                target=target,
                response_function=response_function,
                span=span.attempt(),
                existing_event_id="$existing",
                user_id="@user:localhost",
            ),
        ),
    )
    await child_started.wait()
    await presence_started.wait()
    request_task_cancel(outer, process_shutdown=True)

    try:
        await asyncio.wait_for(child_cancelled.wait(), timeout=1.0)
        assert not outer.done()
        assert span.registered == child_tasks
    finally:
        for child in child_tasks:
            if not child.done():
                child.cancel()
        release_child.set()
        await asyncio.gather(outer, *child_tasks, return_exceptions=True)

    assert span.stop_buttons == []


@pytest.mark.asyncio
async def test_attempt_task_error_during_forwarded_cancellation_is_logged() -> None:
    """An attempt task that errors while unwinding the forced cancel must be reported."""
    runner, _span = _runner()
    inner_started = asyncio.Event()

    async def misbehaving_attempt() -> None:
        inner_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            msg = "cleanup failed during cancellation"
            raise RuntimeError(msg) from None

    task = asyncio.create_task(misbehaving_attempt())
    await inner_started.wait()
    await _forward_cancel_to_attempt_task(
        task,
        asyncio.CancelledError(_SYNC_RESTART_CANCEL_MSG),
        logger=runner.deps.logger,
    )

    error_calls = runner.deps.logger.error.call_args_list
    assert len(error_calls) == 1
    assert error_calls[0].args == ("Response attempt task failed while unwinding forwarded cancellation",)
    assert error_calls[0].kwargs["error"] == "cleanup failed during cancellation"


@pytest.mark.asyncio
async def test_a_straggling_attempt_is_waited_out_after_a_forwarded_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An attempt that outlives the forwarded-cancel wait is still owned until it exits.

    Its reply's span ends only after the attempt returns, so a late progress write can never follow the span's note.
    """
    monkeypatch.setattr(response_attempt_module, "_FORWARDED_CANCEL_WAIT_SECONDS", 0.01)
    runner, _span = _runner()
    inner_started = asyncio.Event()
    release = asyncio.Event()

    async def stubborn_attempt() -> None:
        inner_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # Resist the forwarded cancel past the wait, then fail.
            await release.wait()
            msg = "late cleanup failure"
            raise RuntimeError(msg) from None

    task = asyncio.create_task(stubborn_attempt())
    await inner_started.wait()
    forward = asyncio.create_task(
        _forward_cancel_to_attempt_task(
            task,
            asyncio.CancelledError(_SYNC_RESTART_CANCEL_MSG),
            logger=runner.deps.logger,
        ),
    )
    while not runner.deps.logger.warning.called:  # noqa: ASYNC110
        await asyncio.sleep(0.005)
    assert not forward.done()

    release.set()
    await forward

    assert task.done()
    runner.deps.logger.warning.assert_called_once()
    error_calls = runner.deps.logger.error.call_args_list
    assert len(error_calls) == 1
    assert error_calls[0].args == ("Response attempt task failed while unwinding forwarded cancellation",)
    assert error_calls[0].kwargs["error"] == "late cleanup failure"


@pytest.mark.asyncio
async def test_a_repeated_cancel_while_the_attempt_unwinds_propagates_once_it_exited() -> None:
    """A second cancellation of the owner is forwarded too, and raised only after the attempt exited."""
    runner, _span = _runner()
    inner_started = asyncio.Event()
    cancels = 0
    release = asyncio.Event()

    async def attempt() -> None:
        nonlocal cancels
        inner_started.set()
        while cancels < 2:
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancels += 1
        raise asyncio.CancelledError

    task = asyncio.create_task(attempt())
    await inner_started.wait()
    forward = asyncio.create_task(
        _forward_cancel_to_attempt_task(
            task,
            asyncio.CancelledError(_SYNC_RESTART_CANCEL_MSG),
            logger=runner.deps.logger,
        ),
    )
    while cancels < 1:  # noqa: ASYNC110
        await asyncio.sleep(0)
    forward.cancel()
    with pytest.raises(asyncio.CancelledError):
        await forward

    assert task.done()
    assert cancels == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancel_args", "expected_source", "log_method", "log_message"),
    [
        ((USER_STOP_CANCEL_MSG,), "user_stop", "info", "Response cancelled by user"),
        ((_SYNC_RESTART_CANCEL_MSG,), "sync_restart", "info", "Response interrupted by sync restart"),
        ((), "interrupted", "warning", "Response interrupted — traceback for diagnosis"),
    ],
)
async def test_response_attempt_cancellation_returns_its_cancellation_and_logs_provenance(
    cancel_args: tuple[str, ...],
    expected_source: str,
    log_method: str,
    log_message: str,
) -> None:
    """A cancelled attempt returns its classified cancellation and logs its provenance."""
    target = MessageTarget.resolve("!room:localhost", "$thread", "$reply")
    runner, span = _runner()

    async def response_function(_message_id: str | None) -> None:
        raise asyncio.CancelledError(*cancel_args)

    ended = await runner.run(
        ResponseAttemptRequest(
            target=target,
            response_function=response_function,
            span=span.attempt(),
            existing_event_id="$existing",
        ),
    )

    assert ended == Cancelled(expected_source)
    getattr(runner.deps.logger, log_method).assert_called_once()
    log_call = getattr(runner.deps.logger, log_method).call_args
    assert log_call.args[0] == log_message
    assert log_call.kwargs["message_id"] == "$existing"


@pytest.mark.asyncio
async def test_run_cancellable_span_work_preserves_user_stop_provenance() -> None:
    """Cancelling a span-registered child task via ``SpanRegistry`` returns ``Cancelled('user_stop')``."""
    registry = SpanRegistry()
    registry.expect("span-1")
    started = asyncio.Event()

    async def work() -> str:
        started.set()
        await asyncio.Event().wait()
        return "unreachable"

    outer = asyncio.create_task(
        run_cancellable_span_work(
            register=lambda task: registry.register("span-1", task),
            coroutine=work(),
            logger=MagicMock(),
        ),
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    assert registry.cancel("span-1", cancel_source="user_stop") is True
    assert await asyncio.wait_for(outer, timeout=1) == Cancelled("user_stop")


@pytest.mark.asyncio
async def test_run_cancellable_span_work_forwards_preexisting_outer_cancel_and_reraises() -> None:
    """An outer cancellation already pending on entry forwards to the child and re-raises instead of returning."""
    registered: list[asyncio.Task[object]] = []

    async def work() -> str:
        await asyncio.Event().wait()
        return "unreachable"

    async def outer() -> str | Cancelled:
        current = asyncio.current_task()
        assert current is not None
        current.cancel(_SYNC_RESTART_CANCEL_MSG)
        return await run_cancellable_span_work(
            register=registered.append,
            coroutine=work(),
            logger=MagicMock(),
        )

    with pytest.raises(asyncio.CancelledError, match=_SYNC_RESTART_CANCEL_MSG):
        await asyncio.create_task(outer())
    assert len(registered) == 1
    assert registered[0].cancelled()
    with pytest.raises(asyncio.CancelledError, match=_SYNC_RESTART_CANCEL_MSG):
        registered[0].result()


@pytest.mark.asyncio
async def test_response_attempt_ordinary_error_reraises_without_unwind_failure_log() -> None:
    """An attempt raising an ordinary error logs it once without reporting a forwarded-cancel unwind failure."""
    target = MessageTarget.resolve("!room:localhost", "$thread", "$reply")
    runner, span = _runner()

    async def failing_response(_message_id: str | None) -> None:
        msg = "model failed"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="model failed"):
        await runner.run(
            ResponseAttemptRequest(
                target=target,
                response_function=failing_response,
                span=span.attempt(),
                existing_event_id="$existing",
            ),
        )

    runner.deps.logger.exception.assert_called_once_with("Error during response generation", error="model failed")
    assert all(
        call.args != ("Response attempt task failed while unwinding forwarded cancellation",)
        for call in runner.deps.logger.error.call_args_list
    )
    runner.deps.logger.error.assert_not_called()
