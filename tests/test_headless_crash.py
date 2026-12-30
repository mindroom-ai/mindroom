"""Resume keyed Python sends in fresh processes at real crash boundaries."""

from __future__ import annotations

import asyncio
import json
import signal
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import pytest
from pydantic import BaseModel

from mindroom.headless import HeadlessSession, run_agent, run_turn
from mindroom.llm.errors import ProviderError, ProviderUnavailable
from mindroom.llm.provider import ModelIdentity
from mindroom.llm.runs import VideoBudget
from mindroom.tool_system.authoring import Toolkit, tool
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.support.crash_process import await_barrier, finish_script, hold_for_kill, launch_script, stop_at_barrier
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from mindroom.headless import HeadlessApprovalRequest, HeadlessResult
    from tests.fakes.scripted_model import ScriptStep


_MODULE = "tests.test_headless_crash"
_PROMPT = "Append two lines"
_KEY = "write-lines"
_ANSWER = "Both lines written."
_PROSE = "I will append two lines."
_LONG_TOOL_RESULT = "\n".join(f"Detail {i}: value {i * 7}" for i in range(300))
_IDENTITY = ModelIdentity(id="test-model", provider="Ollama")
_MODEL = {"id": "test-model", "provider": "ollama", "pricing": {"input": 1, "output": 2}}


class _AppendTool(Toolkit):
    """A real tool that records a line before it can be killed."""

    name = "crash_probe"
    root: ClassVar[Path]
    hold_second: ClassVar[bool]

    @tool
    async def append_line(self, text: str) -> str:
        """Append a line to the scenario's output file."""
        with (self.root / "lines").open("a") as out:
            out.write(text + "\n")
        if text == "second" and self.hold_second:
            await hold_for_kill()
        return _LONG_TOOL_RESULT if text == "details" else f"Wrote {text}"


class _Answer(BaseModel):
    count: int


async def _provider_error() -> None:
    msg = "Synthetic provider failure"
    raise ProviderError(msg, provider="Ollama")


async def _provider_unavailable() -> None:
    msg = "Synthetic provider outage"
    raise ProviderUnavailable(msg, provider="Ollama")


def _script(  # noqa: C901, PLR0911 - script each crash boundary explicitly
    mode: str,
    *,
    restarting: bool,
) -> list[list[ScriptStep]]:
    first = calls(tool_call("append_line", "one", text="first"), metrics=usage(100, 20))
    second = calls(tool_call("append_line", "two", text="second"), metrics=usage(200, 30))
    final = answer(_ANSWER, usage(300, 40))
    if mode == "schema":
        return [] if restarting else [answer('{"count": 2}', usage(100, 20))]
    if mode == "provider":
        detail = calls(tool_call("append_line", "detail", text="details"), metrics=usage(100, 20))
        return [final] if restarting else [detail, [Await(_provider_unavailable)]]
    if mode == "provider_call_cap":
        return [final] if restarting else [[Await(_provider_error)]]
    if mode in {"mismatch", "lock"} and restarting:
        return []
    if mode == "approval":
        return [second, final] if restarting else [first, second]
    if restarting:
        if mode in {"answer", "budget"}:
            return []
        if mode in {"during", "steps"}:
            return [final]
        if mode in {"goal", "prose"}:
            finish = calls(tool_call("complete_goal", "goal"), metrics=usage(100, 20))
            return [first, second, finish, final] if mode == "prose" else [second, finish, final]
        return [first, second, final] if mode == "before" else [second, final]
    if mode == "prose":
        return [answer(_PROSE, usage(100, 20)), [Await(hold_for_kill)]]
    if mode in {"before", "lock"}:
        return [[Await(hold_for_kill)]]
    if mode in {"between", "sigint", "budget", "mismatch", "goal"}:
        return [first, [Await(hold_for_kill)]]
    return [first, second, *([] if mode == "steps" else [final])]


@dataclass(frozen=True)
class _Scenario:
    root: Path
    mode: str
    restarting: bool

    @property
    def config(self) -> dict:
        config = {
            "administrators": ["@caller:localhost"],
            "agents": {"coder": {"display_name": "Coder", "tools": [_AppendTool.name]}},
            "models": {"default": _MODEL},
            "memory": {"backend": "none"},
        }
        if self.mode == "approval":
            config["tool_approval"] = {"rules": [{"match": "append_line", "action": "require_approval"}]}
        return config

    async def approve(self, request: HeadlessApprovalRequest) -> bool:
        text = request.arguments["text"]
        with (self.root / "approvals").open("a") as out:
            out.write(f"{text}\n")
        if not self.restarting and text == "second":
            await hold_for_kill()
        return True

    def report(self, model: ScriptedModel, *results: HeadlessResult) -> None:
        report = {
            "requests": len(model.requests),
            "messages": [[m.get_content_string() for m in request.messages] for request in model.requests],
            "results": [asdict(result) for result in results],
        }
        for result in report["results"]:
            if isinstance(result["parsed"], BaseModel):
                result["parsed"] = result["parsed"].model_dump()
        (self.root / ("restarted.json" if self.restarting else "first.json")).write_text(json.dumps(report))

    async def run(self, model: ScriptedModel) -> None:
        mode = self.mode
        storage = self.root / "store"
        prompt = "A different prompt" if self.restarting and mode in {"before", "mismatch"} else _PROMPT
        if mode == "mismatch" and self.restarting:
            async with HeadlessSession(
                self.config,
                agent="coder",
                storage=storage,
                key=_KEY,
                toolkits=[_AppendTool()],
            ) as session:
                with pytest.raises(ValueError, match="prompt"):
                    await session.send(prompt, key=_KEY)
            self.report(model)
            return
        if mode == "lock" and self.restarting:
            with pytest.raises(RuntimeError, match="already open"):
                async with HeadlessSession(
                    self.config,
                    agent="coder",
                    storage=storage,
                    key=_KEY,
                    toolkits=[_AppendTool()],
                ):
                    pytest.fail("Second process opened the same conversation")
            self.report(model)
            return
        if mode == "schema":
            result = await run_agent(prompt, model=_MODEL, storage=storage, key=_KEY, schema=_Answer)
            assert isinstance(result.parsed, _Answer)
        elif mode == "steps":
            async with HeadlessSession(
                self.config,
                agent="coder",
                storage=storage,
                key=_KEY,
                toolkits=[_AppendTool()],
                max_cost_usd=1,
            ) as session:
                plan = await session.send(
                    _PROMPT,
                    key="plan",
                    max_model_calls=2,
                    max_cost_usd=0.00001 if self.restarting else None,
                )
                if not self.restarting:
                    self.report(model, plan)
                    await hold_for_kill()
                done = await session.send("Finish the work", key="finish")
                self.report(model, plan, done)
            return
        else:
            result = await run_turn(
                self.config,
                agent="coder",
                prompt=prompt,
                storage=storage,
                key=_KEY,
                toolkits=[_AppendTool()],
                goal=mode in {"goal", "prose"},
                max_model_calls=1 if mode == "provider_call_cap" else None,
                max_cost_usd=0.0001 if self.restarting and mode == "budget" else 1,
                on_approval=self.approve if mode == "approval" else None,
            )
        self.report(model, result)
        if mode == "answer" and not self.restarting:
            await hold_for_kill()


async def _child(root: Path, mode: str, stage: str) -> None:
    starting = stage == "start"
    scenario = _Scenario(root, mode, not starting)
    _AppendTool.root = root
    _AppendTool.hold_second = starting and mode == "during"
    model = ScriptedModel(_script(mode, restarting=not starting), identity=_IDENTITY)

    async def video_spend() -> None:
        budget = model.requests[0]._video_budget
        assert budget is not None
        if starting:
            budget.calls, budget.result_bytes, budget.overflowed = 8, 27, True
        else:
            assert budget == VideoBudget(calls=8, result_bytes=27, overflowed=True)

    if mode == "between":
        model.turns[0] = [Await(video_spend), *model.turns[0]]
    with pytest.MonkeyPatch.context() as patch:
        install_model_providers(patch, {"default": model})
        try:
            await scenario.run(model)
        except asyncio.CancelledError:
            if mode != "sigint":
                raise
    assert not model.turns


async def _restart(root: Path, mode: str, sig: signal.Signals = signal.SIGKILL) -> dict:
    async with asyncio.timeout(90):
        first = await launch_script(_MODULE, root, mode, "start")
        assert await stop_at_barrier(first, sig) == (0 if sig == signal.SIGINT else -signal.SIGKILL)
        await finish_script(await launch_script(_MODULE, root, mode, "restart"))
    return json.loads((root / "restarted.json").read_text())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "requests", "model_calls", "spend"),
    [
        ("before", 3, 3, 0.00078),
        ("between", 2, 2, 0.00078),
        ("during", 1, 1, 0.00078),
        ("approval", 2, 2, 0.00078),
        ("answer", 0, 3, 0.00078),
        ("sigint", 2, 2, 0.00078),
        ("goal", 3, 3, 0.00092),
        ("prose", 4, 4, 0.00106),
    ],
)
async def test_keyed_send_recovers_at_crash_boundaries(
    tmp_path: Path,
    mode: str,
    requests: int,
    model_calls: int,
    spend: float,
) -> None:
    """A repeated script checks unknown effects, does not repeat finished calls, and carries spend."""
    report = await _restart(tmp_path, mode, signal.SIGINT if mode == "sigint" else signal.SIGKILL)
    (result,) = report["results"]
    assert (tmp_path / "lines").read_text().splitlines() == ["first", "second"]
    assert report["requests"] == requests
    assert (result["text"], result["stop_reason"], result["model_calls"]) == (_ANSWER, "completed", model_calls)
    assert result["run_metadata"]["run_cost_budget"]["run_spend_usd"] == pytest.approx(spend)
    if mode in {"between", "during", "sigint", "goal", "approval"}:
        prompt = "\n".join(report["messages"][0])
        assert "Wrote first" in prompt
        if mode == "during":
            assert "outcome is unknown" in prompt
    if mode == "prose":
        assert _PROSE in report["messages"][0]
        assert any("<interrupted_task>" in message for message in report["messages"][0])
    if mode == "approval":
        assert (tmp_path / "approvals").read_text().splitlines() == ["first", "second", "second"]


@pytest.mark.asyncio
async def test_keyed_plan_is_reused_before_second_send(tmp_path: Path) -> None:
    """Restart returns the saved first step, then runs only the second step."""
    report = await _restart(tmp_path, "steps")
    plan, done = report["results"]
    assert plan == json.loads((tmp_path / "first.json").read_text())["results"][0]
    assert report["requests"] == done["model_calls"] == 1
    assert done["text"] == _ANSWER
    assert done["run_metadata"]["run_cost_budget"]["run_spend_usd"] == pytest.approx(0.00078)
    assert (tmp_path / "lines").read_text().splitlines() == ["first", "second"]


@pytest.mark.asyncio
async def test_keyed_send_cannot_change_a_retained_prompt(tmp_path: Path) -> None:
    """Reject a different prompt without calling the model or repeating any effect."""
    assert (await _restart(tmp_path, "mismatch"))["requests"] == 0
    assert (tmp_path / "lines").read_text().splitlines() == ["first"]


@pytest.mark.asyncio
async def test_keyed_session_is_locked_against_another_process(tmp_path: Path) -> None:
    """Only one process may own the keyed conversation at a time."""
    async with asyncio.timeout(90):
        first = await launch_script(_MODULE, tmp_path, "lock", "start")
        try:
            await await_barrier(first)
            await finish_script(await launch_script(_MODULE, tmp_path, "lock", "restart"))
        finally:
            if first.returncode is None:
                first.kill()
            await first.wait()


@pytest.mark.asyncio
async def test_recovered_cost_can_stop_without_a_new_request(tmp_path: Path) -> None:
    """The amount billed before the crash counts against the new send's cap."""
    report = await _restart(tmp_path, "budget")
    (result,) = report["results"]
    assert report["requests"] == 0
    assert (result["completed"], result["stop_reason"], result["model_calls"]) == (True, "max_cost_usd", 0)
    assert result["run_metadata"]["run_cost_budget"]["run_spend_usd"] == pytest.approx(0.00014)
    assert (tmp_path / "lines").read_text().splitlines() == ["first"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["provider", "provider_call_cap", "schema"])
async def test_keyed_result_reuse_and_retry(tmp_path: Path, mode: str) -> None:
    """A failed answer is retried; a saved structured answer is validated without a new model request."""
    async with asyncio.timeout(90):
        for stage in ("start", "restart"):
            await finish_script(await launch_script(_MODULE, tmp_path, mode, stage))
    first, second = (json.loads((tmp_path / name).read_text()) for name in ("first.json", "restarted.json"))
    if mode != "schema":
        assert first["results"][0]["failed"]
        assert second["results"][0]["text"] == _ANSWER
        assert second["requests"] == 1
        if mode == "provider":
            assert _LONG_TOOL_RESULT in second["messages"][0]
            assert (tmp_path / "lines").read_text().splitlines() == ["details"]
        assert second["results"][0]["model_calls"] == 1
    else:
        assert second["requests"] == 0
        assert first["results"] == second["results"]
        assert second["results"][0]["parsed"] == {"count": 2}


def test_empty_conversation_key_fails_before_storage(tmp_path: Path) -> None:
    """An empty conversation key cannot reserve a storage lock."""
    storage = tmp_path / "store"
    with pytest.raises(ValueError, match="non-empty"):
        HeadlessSession(_Scenario(tmp_path, "empty", False).config, agent="coder", storage=storage, key="")
    assert not storage.exists()


@pytest.mark.asyncio
async def test_repeat_key_in_one_session_charges_only_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached send emits no events and does not charge its spend twice."""
    config = _Scenario(tmp_path, "repeat", False).config
    model = ScriptedModel([answer("First", usage(100, 20)), answer("Second", usage(100, 20))], identity=_IDENTITY)
    install_model_providers(monkeypatch, {"default": model})
    events = []
    async with HeadlessSession(
        config,
        agent="coder",
        toolkits=[_AppendTool()],
        storage=tmp_path,
        key=_KEY,
        max_cost_usd=1,
    ) as session:
        first = await session.send("First", key="first")
        assert await session.send("First", key="first", on_event=events.append) == first
        second = await session.send("Second", key="second")
    assert len(model.requests) == 2
    assert events == []
    assert second.run_metadata["run_cost_budget"]["run_spend_usd"] == pytest.approx(0.00028)


if __name__ == "__main__":
    asyncio.run(_child(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
