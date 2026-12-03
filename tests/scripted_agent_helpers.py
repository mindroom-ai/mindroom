"""Drive agent replies with the scripted provider: read their runs and text, register a probe toolkit, stop a turn.

A test can also end the process right after a run's terminal record is stored (``crash_after_first_terminal_store``).
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar

from mindroom import run_storage
from mindroom.cancellation import request_task_cancel
from mindroom.custom_tools.tool_payloads import custom_tool_payload
from mindroom.llm.events import TextDelta
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.store import ConversationStore
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess
from mindroom.tool_system.events import FailedReply
from mindroom.tool_system.registration import register_tool_with_metadata
from mindroom.tool_system.tool_function import ToolOutcome
from tests.conftest import preserved_builtin_tools
from tests.fakes.scripted_model import Await

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator

    import pytest

    from mindroom.ai import AIStreamChunk
    from mindroom.cancellation import TaskCancelSource
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import SaveOutcome
    from mindroom.session_storage.types import ConversationSession, SessionKind


def stored_runs(
    config: Config,
    runtime_paths: RuntimePaths,
    session_id: str,
    *,
    agent_name: str = "general",
) -> list[AnyRunRecord]:
    """Return the runs the agent's replies stored in the session, none when the session does not exist."""
    storage = create_session_storage(agent_name, config, runtime_paths, execution_identity=None)
    session = storage.load_session(session_id)
    return [] if session is None else session.runs


def streamed_text(chunks: Iterable[AIStreamChunk]) -> list[str]:
    """Return the text a reply streamed, in order: its deltas, and a failed turn's reply."""
    return [chunk.text for chunk in chunks if isinstance(chunk, TextDelta | FailedReply)]


@contextmanager
def registered_toolkit(name: str, toolkit: type[Toolkit]) -> Iterator[None]:
    """Register ``toolkit`` as the built-in tool ``name`` for one block and restore the built-in tools afterwards."""
    with preserved_builtin_tools():

        @register_tool_with_metadata(
            name=name,
            file_access=ToolFileAccess.NONE,
            display_name=name,
            description=f"The {name} test toolkit.",
            category=ToolCategory.DEVELOPMENT,
        )
        def factory() -> type[Toolkit]:
            return toolkit

        yield


PROBE_TOOL = "agent_path_probe"


class ProbeTools(Toolkit):
    """Tools an agent-path reply calls: a shell that answers or keeps running, a save that keeps running, and more.

    A call that keeps running sets ``running`` and waits to be cancelled, so a test can stop the turn mid-call.
    ``thread_model`` answers as the thread-model tool does, and as that tool does, a switch for the current
    response stops the run after it.
    """

    running: ClassVar[asyncio.Event]

    def __init__(self) -> None:
        super().__init__(
            name="ai_probe",
            tools=[
                self.run_shell_command,
                self.save_file,
                self.read_file,
                self.inspect,
                self.dangerous,
                self.thread_model,
            ],
        )

    @classmethod
    async def _keep_running(cls) -> str:
        cls.running.set()
        await asyncio.Event().wait()
        raise AssertionError

    async def run_shell_command(self, cmd: str) -> str:
        """Run one shell command; ``pwd`` answers at once and anything else keeps running.

        Args:
            cmd: The command.

        """
        return "/app" if cmd == "pwd" else await self._keep_running()

    async def save_file(self, file_name: str) -> str:
        """Save a file; the save keeps running.

        Args:
            file_name: The file.

        """
        del file_name
        return await self._keep_running()

    async def read_file(self, path: str) -> str:
        """Read a file.

        Args:
            path: The file.

        """
        return f"contents of {path}"

    async def inspect(self, path: str) -> str:
        """Inspect a file.

        Args:
            path: The file.

        """
        del path
        return "ready"

    async def dangerous(self, value: int) -> str:
        """Do something that needs approval.

        Args:
            value: The value.

        """
        return f"did {value}"

    async def thread_model(
        self,
        action: str = "switch",
        model_name: str | None = None,
        when: str = "next-turn",
    ) -> str | ToolOutcome:
        """Switch the thread's model.

        Args:
            action: Write operation to perform.
            model_name: The configured model.
            when: When the switch takes effect.

        """
        if action != "switch" or model_name not in {"default", "large"}:
            return custom_tool_payload(
                "thread_model",
                "error",
                action=action,
                message=f"Unknown model '{model_name}'.",
            )
        payload = custom_tool_payload("thread_model", "ok", action="switch", model=model_name, when=when)
        return ToolOutcome(content=payload, stop_after_call=True) if when == "after-toolcall" else payload


@contextmanager
def registered_probe_tools() -> Iterator[type[ProbeTools]]:
    """Register ``ProbeTools`` as ``PROBE_TOOL`` for one test, with a fresh ``running`` event."""
    ProbeTools.running = asyncio.Event()
    with registered_toolkit(PROBE_TOOL, ProbeTools):
        yield ProbeTools


def raising(error: BaseException) -> Await:
    """A scripted step that fails the request with ``error``, as a provider or a cancellation does mid-stream."""

    async def raise_it() -> None:
        raise error

    return Await(raise_it)


def stop_turn(cancel_source: TaskCancelSource | None = None) -> Await:
    """A scripted step that cancels the task running the model, as a stop or a restart does mid-stream."""

    async def stop() -> None:
        task = asyncio.current_task()
        assert task is not None
        request_task_cancel(task, cancel_source=cancel_source)
        await asyncio.sleep(0)

    return Await(stop)


class ProcessCrash(BaseException):
    """The process dying, which no handler of the turn catches."""


def lock_completed_run_save(monkeypatch: pytest.MonkeyPatch, agent_name: str) -> None:
    """Fail only the chosen agent's completed row write, as if SQLite exhausted its busy timeout."""
    save = ConversationStore._save

    def save_unless_locked(
        store: ConversationStore,
        session: ConversationSession,
        data: dict[str, Any],
        kind: SessionKind,
        **kwargs: Any,  # noqa: ANN401
    ) -> SaveOutcome:
        if data.get("agent_id") == agent_name and data["status"] == "COMPLETED":
            msg = "database is locked"
            raise sqlite3.OperationalError(msg)
        return save(store, session, data, kind, **kwargs)

    monkeypatch.setattr(ConversationStore, "_save", save_unless_locked)


def crash_after_first_terminal_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """End the process with ``ProcessCrash`` right after the first terminal record a run hands over is stored."""
    store_persist = run_storage.persist_to
    crashed = False

    def persist_to(*args: Any, **kwargs: Any) -> Callable[[AnyRunRecord], Awaitable[None]]:  # noqa: ANN401
        persist = store_persist(*args, **kwargs)

        async def persist_then_crash(record: AnyRunRecord) -> None:
            nonlocal crashed
            await persist(record)
            if not crashed:
                crashed = True
                raise ProcessCrash

        return persist_then_crash

    monkeypatch.setattr(run_storage, "persist_to", persist_to)


__all__ = [
    "PROBE_TOOL",
    "ProbeTools",
    "ProcessCrash",
    "crash_after_first_terminal_store",
    "lock_completed_run_save",
    "raising",
    "registered_probe_tools",
    "registered_toolkit",
    "stop_turn",
    "stored_runs",
    "streamed_text",
]
