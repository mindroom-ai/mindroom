"""Kill the detached-run owner at durable boundaries and recover in a fresh process."""

from __future__ import annotations

import asyncio
import signal
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from mindroom import run_storage
from mindroom.api.run_service import RunService
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.constants import resolve_runtime_paths, subagent_sessions_dir
from mindroom.event_journal.api_runs import ApiRunStore
from mindroom.event_journal.store import EventJournalStore
from mindroom.llm.runs import joined_texts
from mindroom.session_storage.store import persist_to as store_persist_to
from mindroom.tool_system.authoring import Toolkit, tool
from tests.api.conftest import publish_api_config
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.runtime_fakes import openai_compat_app
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.turn_mocks import install_model_providers
from tests.test_api_run_service import IDENTITY, run_config, wait_ended

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.event_journal.api_runs import ApiRun
    from mindroom.llm.runs import AnyRunRecord


async def _hold() -> None:
    print("ready to kill", flush=True)
    await asyncio.Event().wait()


_CHILD_MODES = {"child", "child_term", "child_cancel"}


class _AppendTool(Toolkit):
    """A real tool whose effects are visible outside the killed process."""

    name = "run_probe"
    path: ClassVar[Path]
    hold_second: ClassVar[bool] = False
    inside_second: ClassVar[asyncio.Event]
    mode: ClassVar[str]

    @tool
    async def append_line(self, text: str) -> str:
        """Append one line, then optionally wait while the call is still in flight."""
        with self.path.open("a") as stream:
            stream.write(text + "\n")
        if text == "second" and self.hold_second:
            self.inside_second.set()
            if self.mode == "during" or self.mode in _CHILD_MODES - {"child_cancel"}:
                await _hold()
            else:
                await asyncio.Event().wait()
        return f"Wrote {text}"


def _model(mode: str, restart: bool) -> ScriptedModel:
    prose = "I will append two lines." if mode == "answer" else None
    first = calls(tool_call("append_line", "one", text="first"), content=prose, metrics=usage(100, 20))
    second = calls(tool_call("append_line", "two", text="second"), metrics=usage(200, 30))
    final = answer("Both lines written.", usage(300, 40))
    if mode in _CHILD_MODES | {"cost"}:
        delegate = calls(
            tool_call("run_subagent", "child", agent_name="child", task="Append a line"),
            metrics=usage(100, 20),
        )
        if restart:
            return ScriptedModel([final], identity=IDENTITY)
        child = [second] if mode in _CHILD_MODES else [answer("Child completed.", usage(200, 30)), [Await(_hold)]]
        return ScriptedModel([delegate, *child], identity=IDENTITY)
    if restart:
        scripts = {"between": [second, final], "during": [final], "answer": [], "cancel": []}
        return ScriptedModel(scripts[mode], identity=IDENTITY)
    return ScriptedModel([first, [Await(_hold)] if mode == "between" else second, final], identity=IDENTITY)


def _pause_after_session_answer(patch: pytest.MonkeyPatch) -> None:
    def persist(*args: Any, **kwargs: Any) -> Callable[[AnyRunRecord], Awaitable[None]]:  # noqa: ANN401
        save = store_persist_to(*args, **kwargs)

        async def saved(record: AnyRunRecord) -> None:
            await save(record)
            await _hold()

        return saved

    patch.setattr(run_storage, "persist_to", persist)


async def _child(root: Path, mode: str, *, restart: bool) -> None:  # noqa: C901, PLR0912, PLR0915 - explicit crash barriers
    paths = resolve_runtime_paths(config_path=root / "config.yaml", storage_path=root / "data")
    config = run_config()
    config.agents["general"].tools = ["run_probe"]
    requester = "@caller:example.org" if mode in _CHILD_MODES | {"cost"} else None
    if requester:
        access = ResponderAccessConfig(users=[requester])
        config.agents["general"].access = access
        config.agents["general"].delegate_to = ["child"]
        config.agents["child"] = AgentConfig(display_name="Child", tools=["run_probe"], access=access)
    app = openai_compat_app(paths)
    publish_api_config(app, config)
    store = EventJournalStore.open_sqlite(root / "journal.sqlite3")
    service = RunService(app, paths, store.api_runs)
    _AppendTool.path = root / "lines"
    _AppendTool.hold_second = not restart and mode in _CHILD_MODES | {"during", "cancel"}
    _AppendTool.inside_second = asyncio.Event()
    _AppendTool.mode = mode
    model = _model(mode, restart)
    stop = asyncio.Event()
    if mode == "child_term" and not restart:
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    try:
        with pytest.MonkeyPatch.context() as patch, registered_toolkit("run_probe", _AppendTool):
            install_model_providers(patch, {"default": model})
            if mode == "answer" and not restart:
                _pause_after_session_answer(patch)
            if mode == "cancel" and not restart:
                original_cancel = ApiRunStore.cancel

                async def save_cancel(self: ApiRunStore, run_id: str, owner: str, caller: str) -> ApiRun | None:
                    saved = await original_cancel(self, run_id, owner, caller)
                    assert saved is not None
                    assert saved.cancel_requested
                    await _hold()
                    return saved

                patch.setattr(ApiRunStore, "cancel", save_cancel)
            await service.start()
            if restart:
                row = await store.api_runs.get((root / "id").read_text(), "caller")
                assert row is not None
                await wait_ended(store.api_runs, row)
                assert not model.turns
                if mode in _CHILD_MODES:
                    (handle,) = subagent_sessions_dir(paths).glob("*.json")
                    prompt = "\n".join(m.get_content_string() for m in model.requests[0].messages)
                    assert handle.stem in prompt
                    assert "Continue one with continue_subagent" in prompt
                    status = "cancelled" if mode == "child_term" else "failed"
                    assert f'"status":"{status}"' in handle.read_text().replace(" ", "")
                if mode in {"between", "during"}:
                    messages = model.requests[0].messages
                    assert any(m.role == "tool" and "Wrote first" in m.get_content_string() for m in messages)
                    if mode == "during":
                        assert any(
                            "may" in m.get_content_string() and "append_line" in m.get_content_string()
                            for m in messages
                        )
            else:
                row, _ = await service.submit("caller", requester, "restart-key", "general", "Append two lines")
                (root / "id").write_text(row.id)
                if mode == "cancel":
                    await _AppendTool.inside_second.wait()
                    await service.cancel(row)
                if mode == "child_cancel":
                    await _AppendTool.inside_second.wait()
                    ended = await service.cancel(row)
                    assert (ended.state, ended.cost_usd) == ("cancelled", None)
                else:
                    await stop.wait()
    finally:
        await service.close()
        await store.close()


async def _launch(root: Path, mode: str, stage: str) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "tests.test_api_run_crash",
        str(root),
        mode,
        stage,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )


async def _crash_and_restart(tmp_path: Path, mode: str) -> None:
    async with asyncio.timeout(90):
        first = await _launch(tmp_path, mode, "start")
        try:
            assert first.stdout is not None
            logs = []
            while (line := await first.stdout.readline()) != b"ready to kill\n":
                assert line, b"".join(logs).decode()
                logs.append(line)
        finally:
            if first.returncode is None:
                if mode == "child_term":
                    first.terminate()
                else:
                    first.kill()
            assert await first.wait() == (0 if mode == "child_term" else -signal.SIGKILL)
        if mode == "answer":
            # The next owner is over the idle restart limit, but the answer was already saved.
            journal = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
            try:
                for _ in range(5):
                    await journal.api_runs.take_over("idle-owner")
            finally:
                await journal.close()
        second = await _launch(tmp_path, mode, "restart")
        try:
            log, _ = await second.communicate()
            assert second.returncode == 0, log.decode()
        finally:
            if second.returncode is None:
                second.kill()
                await second.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["between", "during", "answer", "cancel"])
async def test_a_fresh_process_recovers_the_run_after_sigkill(tmp_path: Path, mode: str) -> None:
    """Recovery consumes no already-run tool, preserves cost, and leaves an unbroken replay cursor."""
    await _crash_and_restart(tmp_path, mode)
    assert (tmp_path / "lines").read_text().splitlines() == ["first", "second"]
    store = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    try:
        run_id = (tmp_path / "id").read_text()
        row = await store.api_runs.get(run_id, "caller")
        assert row is not None
        events = await store.api_runs.events(run_id, 0)
        assert row.restarts == (6 if mode == "answer" else 1)
        assert [event.number for event in events] == list(range(1, row.last_event + 1))
        assert events[-1].kind == "ended"
        started = [event for event in events if event.kind == "tool_started"]
        finished = [event for event in events if event.kind == "tool_finished"]
        assert len(started) == 2
        assert len(finished) == (1 if mode in {"during", "cancel"} else 2)
        if mode == "cancel":
            assert row.state == "cancelled"
            assert row.output is None
            assert row.cost_usd == pytest.approx(0.0004)
        else:
            assert row.state == "completed"
            messages = ["I will append two lines."] if mode == "answer" else []
            messages.append("Both lines written.")
            assert row.output == joined_texts(messages)
            assert row.cost_usd == pytest.approx(0.00078)
            (restart_event,) = [event for event in events if event.kind == "restarted"]
            unknown = [{key: started[-1].data[key] for key in ("call_id", "tool")}] if mode == "during" else []
            assert restart_event.data == {"unknown_calls": unknown}
            assert [e.data["text"] for e in events if e.kind == "message"] == messages
    finally:
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["child", "child_term", "cost"])
async def test_lead_recovery_preserves_subagent_handles_and_received_cost(tmp_path: Path, mode: str) -> None:
    """A lost child handle is named to the lead; a received child's cost carries exactly once."""
    await _crash_and_restart(tmp_path, mode)
    journal = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    try:
        row = await journal.api_runs.get((tmp_path / "id").read_text(), "caller")
        assert row is not None
        assert row.state == "completed", row.error
        if mode == "cost":
            assert row.cost_usd == pytest.approx(0.00078)
        else:
            assert (tmp_path / "lines").read_text().splitlines() == ["second"]
            assert await journal.api_runs.unknown_calls(row)
            assert row.cost_usd is None
    finally:
        await journal.close()


@pytest.mark.asyncio
async def test_cancel_while_a_subagent_works_reports_unknown_cost(tmp_path: Path) -> None:
    """A child expense not received by the lead is not part of an exact total."""
    await _child(tmp_path, "child_cancel", restart=False)


if __name__ == "__main__":
    asyncio.run(_child(Path(sys.argv[1]), sys.argv[2], restart=sys.argv[3] == "restart"))
