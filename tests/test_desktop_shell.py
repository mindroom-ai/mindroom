"""Real subprocess checks for local desktop shell approval, handles, and output capture."""

import asyncio
import contextlib
import os
import shlex
import signal
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from mindroom.desktop.protocol import MAX_SHELL_OUTPUT_BYTES
from mindroom.desktop.shell import (
    DesktopApprovalInterlock,
    DesktopShell,
    DesktopShellError,
    DesktopShellRequest,
    DesktopShellResult,
)

ENVIRONMENT = {"PATH": os.environ["PATH"], "MINDROOM_TEST_LOGIN_VALUE": "from-login"}
REQUESTER = "@user:local"
AGENT = "agent"


def request(
    command: str,
    cwd: Path,
    *,
    request_id: str = "r1",
    timeout: int = 30,
    requester_id: str = REQUESTER,
    agent_name: str = AGENT,
    lifetime_ms: int = 60_000,
    controller_key: str = "",
    max_runtime_seconds: float | None = None,
) -> DesktopShellRequest:
    """Build one short-lived request for real subprocess tests."""
    return DesktopShellRequest(
        request_id,
        requester_id,
        agent_name,
        command,
        str(cwd),
        int(time.time() * 1000) + lifetime_ms,
        timeout,
        controller_key=controller_key,
        max_runtime_seconds=max_runtime_seconds,
    )


def local_shell(**clocks: object) -> DesktopShell:
    """Build a shell with a fixed environment so tests never read the real login profile."""
    return DesktopShell(environment=ENVIRONMENT, **clocks)


@pytest.fixture
def pids(tmp_path: Path) -> Iterator[Path]:
    """Collect PIDs written by commands that deliberately escape, and kill them after the test."""
    directory = tmp_path / "pids"
    directory.mkdir()
    yield directory
    for pid_file in directory.iterdir():
        if pid_file.read_text().strip():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)


async def wait_pending(shell: DesktopShell) -> str:
    """Bound waiting for asynchronous admission without relying on timing."""
    for _ in range(100):
        pending = shell.status()["pending"]
        if pending is not None:
            return pending["approval_id"]
        await asyncio.sleep(0.01)
    pytest.fail("approval request never appeared")


async def wait_for_file(path: Path) -> str:
    """Wait until a command has written a nonempty marker."""
    for _ in range(400):
        if path.exists() and path.read_text().strip():
            return path.read_text().strip()
        await asyncio.sleep(0.01)
    pytest.fail(f"{path.name} was never written")


async def wait_until_gone(pid: int) -> None:
    """Wait until a process no longer exists."""
    for _ in range(400):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.01)
    pytest.fail(f"process {pid} survived")


def completed_output(result: DesktopShellResult) -> str:
    """Read and release a completed command's spool."""
    assert result.state == "completed"
    try:
        return result.output.stdout.pread().decode()
    finally:
        result.output.close()


async def check_until_finished(shell: DesktopShell, handle: str) -> DesktopShellResult:
    """Poll one handle until its process has been reaped."""
    for _ in range(600):
        result = shell.check(REQUESTER, AGENT, handle)
        if result.state != "running":
            return result
        await asyncio.sleep(0.01)
    pytest.fail("handle never finished")


async def wait_until_handles_finish(shell: DesktopShell) -> dict[str, object]:
    """Wait until no retained handle is running, then return every handle's state."""
    for _ in range(600):
        states = {entry["handle"]: entry["state"] for entry in shell.status()["handles"]}
        if "running" not in states.values():
            return states
        await asyncio.sleep(0.01)
    pytest.fail("handles never finished")


@pytest.mark.asyncio
async def test_command_starts_only_after_matching_approval(tmp_path: Path) -> None:
    """Wrong IDs cannot approve and no process starts before local consent."""
    shell = local_shell()
    marker = tmp_path / "marker"
    task = asyncio.create_task(shell.execute(request("printf approved > marker; printf done", tmp_path)))
    approval_id = await wait_pending(shell)
    assert not marker.exists()
    with pytest.raises(DesktopShellError):
        shell.decide("wrong", approved=True)
    assert not marker.exists()
    shell.decide(approval_id, approved=True)
    result = await task
    assert marker.read_text() == "approved"
    assert (result.state, result.exit_code) == ("completed", 0)
    # A finished command is retained as a handle until its caller hands its output over.
    assert [entry["handle"] for entry in shell.status()["handles"]] == [result.handle]
    assert completed_output(result) == "done"
    shell.hand_over(result)
    assert (shell.status()["pending"], shell.status()["handles"]) == (None, [])
    await shell.close()


@pytest.mark.asyncio
async def test_commands_use_the_captured_environment_and_split_streams(tmp_path: Path) -> None:
    """Commands run with the captured environment and always capture stdout and stderr separately."""
    shell = local_shell()
    shell.grant(60)
    command = 'printf "$MINDROOM_TEST_LOGIN_VALUE\\n"; printf "warning\\n" >&2; cat; printf "last"'

    result = await shell.execute(request(command, tmp_path, request_id="r-split"))
    assert result.state == "completed"
    assert result.exit_code == 0
    assert result.output.stdout.pread().decode() == "from-login\nlast"
    assert result.output.stderr.pread().decode() == "warning\n"
    await shell.close()


@pytest.mark.asyncio
async def test_late_approval_near_ttl_backgrounds_immediately_without_overwaiting(tmp_path: Path) -> None:
    """When remaining TTL is within the safety margin, execute starts and backgrounds immediately."""
    shell = local_shell()
    shell.grant(60)
    started = time.monotonic()
    result = await shell.execute(request("sleep 30", tmp_path, timeout=30, lifetime_ms=400))
    elapsed = time.monotonic() - started
    assert result.state == "running"
    assert result.handle is not None
    assert elapsed < 0.5
    await shell.close()


@pytest.mark.asyncio
async def test_invalid_stderr_offset_is_rejected_without_dropping_handle(tmp_path: Path) -> None:
    """An invalid stderr_offset fails without modifying or handing over a completed handle."""
    shell = local_shell()
    shell.grant(60)
    result = await shell.execute(request("printf 'ok'; printf 'é' >&2", tmp_path))
    assert result.handle is not None
    for bad in (-1, 99, 1):
        with pytest.raises(DesktopShellError, match="stderr offset"):
            shell.check(REQUESTER, AGENT, result.handle, stderr_offset=bad)
    checked = shell.check(REQUESTER, AGENT, result.handle, offset=0, stderr_offset=0)
    assert checked.output.stdout.pread().decode() == "ok"
    assert checked.output.stderr.pread().decode() == "é"
    await shell.close()


@pytest.mark.asyncio
async def test_rejection_and_expiry_never_start_process(tmp_path: Path) -> None:
    """Denied, replayed, and expired requests leave no side effects."""
    shell = local_shell()
    marker = tmp_path / "marker"
    task = asyncio.create_task(shell.execute(request("touch marker", tmp_path)))
    shell.decide(await wait_pending(shell), approved=False)
    with pytest.raises(DesktopShellError, match="denied"):
        await task
    assert not marker.exists()
    with pytest.raises(DesktopShellError):
        await shell.execute(request("touch marker", tmp_path, request_id="r1"))
    expired = request("touch marker", tmp_path, request_id="r2")
    expired = DesktopShellRequest(
        expired.request_id,
        expired.requester_id,
        expired.agent_name,
        expired.command,
        expired.cwd,
        0,
    )
    with pytest.raises(DesktopShellError):
        await shell.execute(expired)
    assert not marker.exists()
    await shell.close()


@pytest.mark.asyncio
async def test_lease_expires_using_monotonic_clock(tmp_path: Path) -> None:
    """A lease expires against monotonic time despite stable wall time."""
    now = [100.0]
    shell = local_shell(clock=lambda: 100.0, monotonic_clock=lambda: now[0])
    shell.grant(60)
    first = DesktopShellRequest("r1", REQUESTER, AGENT, "printf yes", str(tmp_path), 150_000)
    assert completed_output(await shell.execute(first)) == "yes"
    now[0] += 61
    second = DesktopShellRequest("r2", REQUESTER, AGENT, "printf no", str(tmp_path), 150_000)
    task = asyncio.create_task(shell.execute(second))
    shell.decide(await wait_pending(shell), approved=True)
    assert completed_output(await task) == "no"
    await shell.close()


def test_auto_approval_remaining_seconds_is_whole_and_never_zero_while_live() -> None:
    """The remaining lease rounds up, so its last fraction of a second still reads as one second."""
    now = [100.0]
    shell = local_shell(monotonic_clock=lambda: now[0])
    shell.grant(60)
    readings = []
    for elapsed in (0.0, 0.5, 59.25, 0.25):
        now[0] += elapsed
        readings.append(shell.status()["auto_approve_remaining_seconds"])
    shell.grant(until_revoked=True)
    readings.append(shell.status()["auto_approve_remaining_seconds"])
    assert readings == [60, 60, 1, 0, 0]
    assert {type(reading) for reading in readings} == {int}


@pytest.mark.asyncio
async def test_until_revoked_grant_outlives_any_timed_lease_until_revoke(tmp_path: Path) -> None:
    """An until-revoked grant is still active after an hour of fake monotonic time, and revoke ends it."""
    now = [100.0]
    shell = local_shell(clock=lambda: 100.0, monotonic_clock=lambda: now[0])
    shell.grant(until_revoked=True)
    now[0] += 3_601
    status = shell.status()
    assert (status["auto_approve_until_revoked"], status["auto_approve_remaining_seconds"]) == (True, 0)
    first = DesktopShellRequest("r1", REQUESTER, AGENT, "printf still-approved", str(tmp_path), 150_000)
    assert completed_output(await shell.execute(first)) == "still-approved"
    shell.revoke()
    assert shell.status()["auto_approve_until_revoked"] is False
    second = DesktopShellRequest("r2", REQUESTER, AGENT, "touch marker", str(tmp_path), 150_000)
    task = asyncio.create_task(shell.execute(second))
    shell.decide(await wait_pending(shell), approved=False)
    with pytest.raises(DesktopShellError, match="denied"):
        await task
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.asyncio
async def test_approval_can_start_an_until_revoked_grant(tmp_path: Path) -> None:
    """A decision may approve once and keep approving, but never combine two grant kinds."""
    shell = local_shell()
    first = asyncio.create_task(shell.execute(request("printf first", tmp_path)))
    approval_id = await wait_pending(shell)
    for invalid in ({"auto_approve_seconds": 60, "auto_approve_until_revoked": True}, {"auto_approve_seconds": 59}):
        with pytest.raises(DesktopShellError):
            shell.decide(approval_id, approved=True, **invalid)
    shell.decide(approval_id, approved=True, auto_approve_until_revoked=True)
    assert completed_output(await first) == "first"
    assert completed_output(await shell.execute(request("printf second", tmp_path, request_id="r2"))) == "second"
    await shell.close()


@pytest.mark.parametrize(
    "grant",
    [
        {},
        {"duration_seconds": 59},
        {"duration_seconds": 3601},
        {"duration_seconds": True},
        {"duration_seconds": 60, "until_revoked": True},
        {"until_revoked": False},
    ],
)
@pytest.mark.asyncio
async def test_grant_requires_exactly_one_bounded_or_until_revoked_choice(grant: dict[str, object]) -> None:
    """Grants are either 60 to 3600 seconds or until revoked."""
    shell = local_shell()
    with pytest.raises(DesktopShellError):
        shell.grant(**grant)
    assert shell.status()["auto_approve_remaining_seconds"] == 0
    assert shell.status()["auto_approve_until_revoked"] is False
    await shell.close()


@pytest.mark.asyncio
async def test_revoke_stops_running_process_group(tmp_path: Path, pids: Path) -> None:
    """Revocation kills an active command before its delayed write."""
    shell = local_shell()
    shell.grant(60)
    command = f"echo $$ > {pids / 'leader.pid'}; sleep 2; touch marker"
    task = asyncio.create_task(shell.execute(request(command, tmp_path)))
    leader = int(await wait_for_file(pids / "leader.pid"))
    assert shell.status()["active_request_id"] == "r1"
    shell.revoke()
    with pytest.raises(DesktopShellError, match="stopped"):
        await asyncio.wait_for(task, timeout=3)
    await wait_until_gone(leader)
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.asyncio
async def test_status_hides_active_request_id_from_a_different_caller(tmp_path: Path, pids: Path) -> None:
    """Another caller sees that a command is active, but not its request ID."""
    shell = local_shell()
    shell.grant(60)
    command = f"echo $$ > {pids / 'leader.pid'}; sleep 2; touch marker"
    task = asyncio.create_task(shell.execute(request(command, tmp_path)))
    leader = int(await wait_for_file(pids / "leader.pid"))
    assert shell.status(caller=(REQUESTER, AGENT))["active_request_id"] == "r1"
    assert shell.status(caller=("@other:local", "other-agent"))["active_request_id"] is None
    shell.revoke()
    with pytest.raises(DesktopShellError, match="stopped"):
        await asyncio.wait_for(task, timeout=3)
    await wait_until_gone(leader)
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.asyncio
async def test_revoke_kills_term_resistant_child_after_parent_exits(tmp_path: Path, pids: Path) -> None:
    """Revocation escalates even when shell exits and redirected pipes close."""
    shell = local_shell()
    shell.grant(60)
    script = (
        "import os, pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); "
        "time.sleep(30)"
    )
    pid_file = pids / "child.pid"
    command = (
        f"{shlex.quote(sys.executable)} -c {shlex.quote(script)} {shlex.quote(str(pid_file))} >/dev/null 2>&1 & wait"
    )
    task = asyncio.create_task(shell.execute(request(command, tmp_path)))
    child = int(await wait_for_file(pid_file))
    shell.revoke()
    with pytest.raises(DesktopShellError, match="stopped"):
        await asyncio.wait_for(task, timeout=3)
    await wait_until_gone(child)
    await shell.close()


@pytest.mark.asyncio
async def test_successful_parent_exit_stops_background_group_before_result(tmp_path: Path, pids: Path) -> None:
    """A successful command keeps its result but cannot leave an ordinary background child running."""
    shell = local_shell()
    shell.grant(60)
    command = f"printf done; (sleep 1; printf survived > marker) >/dev/null 2>&1 & echo $! > {pids / 'child.pid'}"
    result = await shell.execute(request(command, tmp_path))
    assert (result.exit_code, completed_output(result)) == (0, "done")
    await wait_until_gone(int((pids / "child.pid").read_text()))
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.asyncio
async def test_detached_pipe_holder_blocks_neither_execute_nor_close(tmp_path: Path, pids: Path) -> None:
    """A descendant in its own session may keep the pipes, but every call still returns promptly."""
    shell = local_shell()
    shell.grant(60)
    script = "import os, time; os.setsid(); time.sleep(8)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)} & echo $! > {pids / 'detached.pid'}; printf ok"
    started = time.monotonic()
    result = await asyncio.wait_for(shell.execute(request(command, tmp_path, timeout=1)), timeout=4)
    assert (result.exit_code, completed_output(result)) == (0, "ok")
    await asyncio.wait_for(shell.close(), timeout=2)
    assert time.monotonic() - started < 4


@pytest.mark.asyncio
async def test_command_past_inline_wait_becomes_a_handle_with_full_output(tmp_path: Path) -> None:
    """A command still running after its inline wait keeps running; checking collects its complete output."""
    shell = local_shell()
    shell.grant(60)
    command = "printf 'early\\n'; while [ ! -f release ]; do sleep 0.05; done; printf late; exit 7"
    running = await asyncio.wait_for(shell.execute(request(command, tmp_path, timeout=1)), timeout=4)
    assert (running.state, running.exit_code) == ("running", None)
    assert running.handle is not None
    assert running.output.stdout.tail(1024) == b"early\n"
    [entry] = shell.status()["handles"]
    assert entry["handle"] == running.handle
    assert (entry["requester_id"], entry["agent_name"], entry["state"]) == (REQUESTER, AGENT, "running")
    assert entry["command_preview"] == command
    assert entry["elapsed_seconds"] >= 1
    assert shell.check(REQUESTER, AGENT, running.handle).state == "running"
    (tmp_path / "release").touch()
    completed = await check_until_finished(shell, running.handle)
    assert (completed.state, completed.exit_code, completed.output.stdout.pread()) == ("completed", 7, b"early\nlate")
    # A finished handle stays until its caller confirms the output arrived.
    assert shell.check(REQUESTER, AGENT, running.handle).state == "completed"
    shell.hand_over(completed)
    assert shell.status()["handles"] == []
    with pytest.raises(DesktopShellError, match="Unknown shell handle"):
        shell.check(REQUESTER, AGENT, running.handle)
    await shell.close()


@pytest.mark.asyncio
async def test_inline_wait_leaves_margin_before_command_expiry(tmp_path: Path) -> None:
    """A long requested wait is capped so the reply can still arrive before the command lifetime ends."""
    shell = local_shell()
    shell.grant(60)
    started = time.monotonic()
    result = await shell.execute(request("sleep 30", tmp_path, timeout=60, lifetime_ms=5_000))
    assert result.state == "running"
    assert time.monotonic() - started < 3
    await shell.close()


@pytest.mark.asyncio
async def test_handles_belong_to_the_exact_requester_and_agent(tmp_path: Path) -> None:
    """Another requester or agent sees the same error as for a handle that never existed."""
    shell = local_shell()
    shell.grant(60)
    running = await shell.execute(request("sleep 30", tmp_path, timeout=1))
    assert running.handle is not None
    for requester_id, agent_name, handle in (
        ("@other:local", AGENT, running.handle),
        (REQUESTER, "other-agent", running.handle),
        (REQUESTER, AGENT, "shell:missing"),
    ):
        with pytest.raises(DesktopShellError, match=r"^Unknown shell handle\.$"):
            shell.check(requester_id, agent_name, handle)
        with pytest.raises(DesktopShellError, match=r"^Unknown shell handle\.$"):
            shell.kill(requester_id, agent_name, handle)
    assert shell.check(REQUESTER, AGENT, running.handle).state == "running"
    assert shell.kill(REQUESTER, AGENT, running.handle, force=True) == "killed"
    killed = await check_until_finished(shell, running.handle)
    assert (killed.state, killed.exit_code) == ("killed", -signal.SIGKILL)
    killed.output.close()
    await shell.close()


@pytest.mark.asyncio
async def test_only_kill_shell_reports_killed_and_a_self_signalled_command_completes(tmp_path: Path) -> None:
    """A handle stopped by kill_shell finishes as killed; one that signals itself still completed."""
    shell = local_shell()
    shell.grant(60)
    stopped = await shell.execute(request("printf before; sleep 30", tmp_path, timeout=1))
    command = "while [ ! -f release ]; do sleep 0.05; done; kill -TERM $$"
    ended = await shell.execute(request(command, tmp_path, request_id="r2", timeout=1))
    assert stopped.handle is not None
    assert ended.handle is not None
    assert shell.kill(REQUESTER, AGENT, stopped.handle) == "killed"
    (tmp_path / "release").touch()
    assert await wait_until_handles_finish(shell) == {stopped.handle: "killed", ended.handle: "completed"}
    killed = shell.check(REQUESTER, AGENT, stopped.handle)
    assert (killed.state, killed.exit_code, killed.output.stdout.pread()) == ("killed", -signal.SIGTERM, b"before")
    killed.output.close()
    completed = shell.check(REQUESTER, AGENT, ended.handle)
    assert (completed.state, completed.exit_code) == ("completed", -signal.SIGTERM)
    completed.output.close()
    await shell.close()


@pytest.mark.asyncio
async def test_kill_reports_an_already_completed_handle(tmp_path: Path) -> None:
    """Killing a handle whose process already exited reports completion and keeps its output."""
    shell = local_shell()
    shell.grant(60)
    running = await shell.execute(request("sleep 1.5; printf finished", tmp_path, timeout=1))
    assert running.handle is not None
    for _ in range(600):
        if shell.status()["handles"][0]["state"] == "completed":
            break
        await asyncio.sleep(0.01)
    assert shell.kill(REQUESTER, AGENT, running.handle) == "completed"
    assert completed_output(shell.check(REQUESTER, AGENT, running.handle)) == "finished"
    await shell.close()


@pytest.mark.asyncio
async def test_invalid_output_offset_is_rejected_before_a_completed_handle_is_handed_over(tmp_path: Path) -> None:
    """A check with a bad offset changes nothing, so a corrected check still receives the finished output."""
    shell = local_shell()
    shell.grant(60)
    running = await shell.execute(
        request("printf 'é'; while [ ! -f release ]; do sleep 0.05; done; printf ab", tmp_path, timeout=1),
    )
    assert running.handle is not None
    (tmp_path / "release").touch()
    for _ in range(600):
        if shell.status()["handles"][0]["state"] == "completed":
            break
        await asyncio.sleep(0.01)
    for offset, message in (
        (-1, "nonnegative"),
        (True, "nonnegative"),
        (5, "past the captured output"),
        (1, "start of a UTF-8 character"),
    ):
        with pytest.raises(DesktopShellError, match=message):
            shell.check(REQUESTER, AGENT, running.handle, offset=offset)
    completed = shell.check(REQUESTER, AGENT, running.handle, offset=4)
    assert (completed.state, completed.exit_code) == ("completed", 0)
    assert completed.output.stdout.pread(2) == b"ab"
    assert completed_output(completed) == "éab"
    await shell.close()


@pytest.mark.parametrize("stop", ["revoke", "close"])
@pytest.mark.asyncio
async def test_revoke_and_close_kill_and_forget_handles(tmp_path: Path, pids: Path, stop: str) -> None:
    """Revoking or closing the shell kills every handle process group and forgets the handles."""
    shell = local_shell()
    shell.grant(60)
    running = await shell.execute(request(f"echo $$ > {pids / 'leader.pid'}; sleep 30", tmp_path, timeout=1))
    assert running.handle is not None
    leader = int(await wait_for_file(pids / "leader.pid"))
    if stop == "revoke":
        shell.revoke()
    else:
        await asyncio.wait_for(shell.close(), timeout=2)
    await wait_until_gone(leader)
    assert shell.status()["handles"] == []
    with pytest.raises(DesktopShellError, match="Unknown shell handle"):
        shell.check(REQUESTER, AGENT, running.handle)
    await shell.close()


@pytest.mark.asyncio
async def test_local_kill_keeps_the_handle_so_its_owner_sees_it_killed(tmp_path: Path, pids: Path) -> None:
    """The Mac app's per-handle Kill stops the process group, and the owner's next check reports it killed."""
    shell = local_shell()
    shell.grant(60)
    command = f"printf before; echo $$ > {pids / 'leader.pid'}; sleep 30"
    running = await shell.execute(request(command, tmp_path, timeout=1))
    assert running.handle is not None
    leader = int(await wait_for_file(pids / "leader.pid"))
    shell.kill_handle(running.handle)
    shell.kill_handle(running.handle)
    await wait_until_gone(leader)
    assert await wait_until_handles_finish(shell) == {running.handle: "killed"}
    killed = shell.check(REQUESTER, AGENT, running.handle)
    assert (killed.state, killed.exit_code, killed.output.stdout.pread()) == ("killed", -signal.SIGKILL, b"before")
    shell.hand_over(killed)
    with pytest.raises(DesktopShellError, match="Unknown shell handle"):
        shell.kill_handle(running.handle)
    await shell.close()


@pytest.mark.asyncio
async def test_kill_marks_a_handle_killed_only_when_its_signal_was_delivered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process that exits before the signal reaches it is reported by how it really ended."""
    shell = local_shell()
    shell.grant(60)
    running = await shell.execute(request("sleep 30", tmp_path, timeout=1))
    assert running.handle is not None

    def vanished(_pid: int, _signal: int) -> None:
        raise ProcessLookupError

    with monkeypatch.context() as patch:
        patch.setattr(os, "killpg", vanished)
        assert shell.kill(REQUESTER, AGENT, running.handle) == "completed"
        shell.kill_handle(running.handle)
    assert shell.status()["handles"][0]["state"] == "running"
    assert shell.kill(REQUESTER, AGENT, running.handle) == "killed"
    killed = await check_until_finished(shell, running.handle)
    assert (killed.state, killed.exit_code) == ("killed", -signal.SIGTERM)
    killed.output.close()
    await shell.close()


@pytest.mark.asyncio
async def test_killed_handle_keeps_the_exit_code_its_process_returned(tmp_path: Path) -> None:
    """A command that traps TERM and exits cleanly still finishes as killed, with the code it chose."""
    shell = local_shell()
    shell.grant(60)
    command = "trap 'exit 0' TERM; printf ready > ready; while :; do sleep 0.05; done"
    running = await shell.execute(request(command, tmp_path, timeout=1))
    assert running.handle is not None
    await wait_for_file(tmp_path / "ready")
    assert shell.kill(REQUESTER, AGENT, running.handle) == "killed"
    killed = await check_until_finished(shell, running.handle)
    assert (killed.state, killed.exit_code) == ("killed", 0)
    killed.output.close()
    await shell.close()


@pytest.mark.parametrize("first_kill", ["local", "kill_shell"])
@pytest.mark.asyncio
async def test_kill_shell_after_an_earlier_kill_still_replies_killed(tmp_path: Path, first_kill: str) -> None:
    """Once a handle is killed, a later kill_shell never contradicts the check that follows it."""
    shell = local_shell()
    shell.grant(60)
    running = await shell.execute(request("sleep 30", tmp_path, timeout=1))
    assert running.handle is not None
    if first_kill == "local":
        shell.kill_handle(running.handle)
    else:
        assert shell.kill(REQUESTER, AGENT, running.handle) == "killed"
    assert await wait_until_handles_finish(shell) == {running.handle: "killed"}
    assert shell.kill(REQUESTER, AGENT, running.handle) == "killed"
    killed = shell.check(REQUESTER, AGENT, running.handle)
    assert killed.state == "killed"
    killed.output.close()
    await shell.close()


@pytest.mark.asyncio
async def test_handle_capacity_evicts_completed_handles_before_refusing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retained handles stay bounded: the oldest completed one makes room, running ones never do."""
    monkeypatch.setattr("mindroom.desktop.shell._MAX_HANDLES", 2)
    shell = local_shell()
    shell.grant(60)
    finished = await shell.execute(request("sleep 1.2", tmp_path, request_id="r1", timeout=1))
    running = await shell.execute(request("sleep 30", tmp_path, request_id="r2", timeout=1))
    assert finished.handle is not None
    assert running.handle is not None
    for _ in range(600):
        if {entry["handle"]: entry["state"] for entry in shell.status()["handles"]}[finished.handle] == "completed":
            break
        await asyncio.sleep(0.01)
    third = await shell.execute(request("sleep 30", tmp_path, request_id="r3", timeout=1))
    assert {entry["handle"] for entry in shell.status()["handles"]} == {running.handle, third.handle}
    with pytest.raises(DesktopShellError, match="Too many"):
        await shell.execute(request("touch marker", tmp_path, request_id="r4"))
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.asyncio
async def test_output_is_captured_up_to_the_cap_and_reports_truncation(tmp_path: Path) -> None:
    """Complete output is kept up to 10 MiB and anything beyond is reported as truncated."""
    shell = local_shell()
    shell.grant(60)
    small = await shell.execute(request(f"{shlex.quote(sys.executable)} -c 'print(\"x\" * 100_000)'", tmp_path))
    assert (small.output.stdout.size, small.output.stdout.truncated) == (100_001, False)
    assert completed_output(small) == "x" * 100_000 + "\n"
    command = (
        f"{shlex.quote(sys.executable)} -c 'import sys; sys.stdout.write(\"y\" * {MAX_SHELL_OUTPUT_BYTES + 65_536})'"
    )
    large = await shell.execute(request(command, tmp_path, request_id="r2"))
    assert large.output.stdout.truncated is True
    assert MAX_SHELL_OUTPUT_BYTES - 65_536 < large.output.stdout.size <= MAX_SHELL_OUTPUT_BYTES
    assert set(completed_output(large)) == {"y"}
    await shell.close()


@pytest.mark.asyncio
async def test_spool_lives_in_a_private_directory_removed_on_close(tmp_path: Path) -> None:
    """Captured output never lands in the command's directory and the helper directory is removed on close."""
    shell = local_shell()
    shell.grant(60)
    running = await shell.execute(request("printf secret; sleep 30", tmp_path, timeout=1))
    directory = Path(shell._spool_directory())
    assert directory.stat().st_mode & 0o077 == 0
    assert list(tmp_path.iterdir()) == []
    assert running.output.stdout.tail(1024) == b"secret"
    await shell.close()
    assert not directory.exists()


@pytest.mark.asyncio
async def test_approve_once_requires_new_decision_and_revoke_pending(tmp_path: Path) -> None:
    """One approval does not authorize a later command; revoke settles it without a process."""
    shell = local_shell()
    first = asyncio.create_task(shell.execute(request("printf first", tmp_path)))
    shell.decide(await wait_pending(shell), approved=True)
    assert completed_output(await first) == "first"
    second = asyncio.create_task(shell.execute(request("touch marker", tmp_path, request_id="r2")))
    await wait_pending(shell)
    assert shell.status()["pending"]["request_id"] == "r2"
    shell.revoke()
    assert shell.status()["pending"] is None
    with pytest.raises(DesktopShellError, match="did not run"):
        await second
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.asyncio
async def test_wall_clock_rollback_cannot_extend_pending_approval(tmp_path: Path) -> None:
    """Decision uses admitted monotonic deadline even when wall time rolls back."""
    wall = [100.0]
    monotonic = [100.0]
    shell = local_shell(clock=lambda: wall[0], monotonic_clock=lambda: monotonic[0])
    pending = DesktopShellRequest("r1", REQUESTER, AGENT, "touch marker", str(tmp_path), 101000)
    task = asyncio.create_task(shell.execute(pending))
    approval_id = await wait_pending(shell)
    wall[0] = 1.0
    monotonic[0] = 101.1
    with pytest.raises(DesktopShellError, match="Shell approval expired"):
        shell.decide(approval_id, approved=True)
    shell.revoke()
    with pytest.raises(DesktopShellError, match="did not run"):
        await task
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.asyncio
async def test_concurrent_request_rejected_and_close_settles_pending(tmp_path: Path) -> None:
    """Only one command can await approval or its inline wait, and close clears that command."""
    shell = local_shell()
    first = asyncio.create_task(shell.execute(request("touch marker", tmp_path)))
    await wait_pending(shell)
    with pytest.raises(DesktopShellError):
        await shell.execute(request("touch second", tmp_path, request_id="r2"))
    await shell.close()
    with pytest.raises(DesktopShellError, match="did not run"):
        await first
    with pytest.raises(DesktopShellError):
        await shell.execute(request("touch third", tmp_path, request_id="r3"))
    assert not (tmp_path / "marker").exists()


@pytest.mark.asyncio
async def test_cancelling_execute_stops_process_before_delayed_write(tmp_path: Path, pids: Path) -> None:
    """Caller cancellation waits for process group shutdown."""
    shell = local_shell()
    shell.grant(60)
    command = f"echo $$ > {pids / 'leader.pid'}; sleep 2; touch marker"
    task = asyncio.create_task(shell.execute(request(command, tmp_path)))
    leader = int(await wait_for_file(pids / "leader.pid"))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await wait_until_gone(leader)
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.parametrize(
    "command",
    [
        "echo ok" + "\n" * 3_000 + "touch marker",
        "echo ok\n\n\n\ntouch marker",
        "echo ok\n \n\t\n \ntouch marker",
        "echo ok" + " " * 7_000 + "touch marker",
        "echo ok" + "\t" * 65 + "touch marker",
        "echo ok" + "\u00a0" * 65 + "touch marker",
        "echo ok" + "\u3000" * 65 + "touch marker",
        "echo ok #" + "\u2800" * 65 + "\ntouch marker",
        "echo ok #" + " " * 64 + "\u200b\ntouch marker",
        "echo ok #" + "\u3164 " * 33 + "\ntouch marker",
        "echo ok" + "\n\u034f" * 3_000 + "\ntouch marker",
        "echo ok #" + "\ufe0f" * 65 + "\ntouch marker",
        "echo ok #" + "\U000e0100" * 65 + "\ntouch marker",
        "echo ok #" + "\U0001d159" * 65 + "\ntouch marker",
        "echo ok #x" + "\u0301" * 9 + "\ntouch marker",
    ],
    ids=[
        "newlines",
        "three-blank-lines",
        "blank-lines-with-spaces",
        "spaces",
        "tabs",
        "no-break-spaces",
        "wide-spaces",
        "braille-blanks",
        "zero-width-space",
        "hangul-fillers",
        "grapheme-joiner-lines",
        "variation-selectors",
        "supplementary-variation-selectors",
        "null-noteheads",
        "stacked-combining-marks",
    ],
)
@pytest.mark.asyncio
async def test_whitespace_padding_that_could_hide_part_of_a_command_is_refused_before_approval(
    tmp_path: Path,
    command: str,
) -> None:
    """Blank-line and space padding could push the rest of a command out of an approver's view."""
    shell = local_shell()
    with pytest.raises(DesktopShellError, match="hide part of the request"):
        await asyncio.wait_for(shell.execute(request(command, tmp_path)), 5)
    assert shell.status()["pending"] is None
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.parametrize(
    "command",
    [
        "printf one\n\n\nprintf two",
        "python3 - <<'EOF'\nif True:\n" + " " * 63 + "print('deep')\nEOF",
        "printf a" + " " * 64 + "; printf b",
        "printf a #" + " " * 63 + "\u200b",
        "echo caf\u00e9 \u2764\ufe0f \u0928\u092e\u0938\u094d\u0924\u0947 e" + "\u0301" * 8,
    ],
    ids=["two-blank-lines", "indentation", "space-run", "zero-width-space", "accents-emoji-and-devanagari"],
)
@pytest.mark.asyncio
async def test_ordinary_blank_lines_and_indentation_still_reach_approval(tmp_path: Path, command: str) -> None:
    """Two blank lines in a row and indentation up to the limit are ordinary script layout."""
    shell = local_shell()
    task = asyncio.create_task(shell.execute(request(command, tmp_path)))
    approval_id = await wait_pending(shell)
    assert shell.status()["pending"]["command"] == command
    shell.decide(approval_id, approved=False)
    with pytest.raises(DesktopShellError, match="denied"):
        await task
    await shell.close()


@pytest.mark.parametrize("char", ["x", "é"])
@pytest.mark.asyncio
async def test_overlong_working_directory_is_rejected_before_approval(char: str) -> None:
    """The platform path limit counts filesystem bytes and leaves room for the terminating NUL."""
    shell = local_shell()
    max_bytes = os.pathconf("/", "PC_PATH_MAX") - 1
    char_bytes = len(os.fsencode(char))
    cwd = Path("/" + char * ((max_bytes + char_bytes - 1) // char_bytes))
    with pytest.raises(DesktopShellError, match=rf"working directory.*{max_bytes} bytes"):
        await asyncio.wait_for(shell.execute(request("pwd", cwd)), 1)
    assert shell.status()["pending"] is None
    await shell.close()


@pytest.mark.asyncio
async def test_working_directory_existence_is_checked_only_after_approval(tmp_path: Path) -> None:
    """Before local consent the remote caller learns nothing about which directories exist."""
    shell = local_shell()
    prefix = f"{tmp_path}/"
    max_bytes = os.pathconf("/", "PC_PATH_MAX") - 1
    at_limit = Path(prefix + "x" * (max_bytes - len(os.fsencode(prefix))))
    for index, missing in enumerate((tmp_path / "missing", at_limit)):
        task = asyncio.create_task(shell.execute(request("touch marker", missing, request_id=f"missing-{index}")))
        approval_id = await wait_pending(shell)
        assert shell.status()["pending"]["cwd"] == str(missing)
        shell.decide(approval_id, approved=True)
        with pytest.raises(DesktopShellError, match="existing directory; the command did not run"):
            await task
    assert not (tmp_path / "marker").exists()
    for cwd, request_id, error in (
        ("relative/dir", "r2", "absolute"),
        (f"{tmp_path}\x00/x", "r3", "absolute"),
        (f"{tmp_path}/" + "\n" * 4 + "x", "r4", "hide part of the request"),
    ):
        invalid = DesktopShellRequest(request_id, REQUESTER, AGENT, "pwd", cwd, int(time.time() * 1000) + 60_000)
        with pytest.raises(DesktopShellError, match=error):
            await asyncio.wait_for(shell.execute(invalid), 5)
        assert shell.status()["pending"] is None
    await shell.close()


@pytest.mark.asyncio
async def test_decision_clears_the_pending_request_before_the_command_starts(tmp_path: Path) -> None:
    """The local reply to a decision already shows the request as settled, so no stale card stays live."""
    shell = local_shell()
    task = asyncio.create_task(shell.execute(request("printf done", tmp_path)))
    approval_id = await wait_pending(shell)
    shell.decide(approval_id, approved=True)
    assert shell.status()["pending"] is None
    with pytest.raises(DesktopShellError, match="No matching pending"):
        shell.decide(approval_id, approved=True)
    assert completed_output(await task) == "done"
    await shell.close()


@pytest.mark.asyncio
async def test_agent_input_is_refused_while_a_command_awaits_approval(tmp_path: Path) -> None:
    """Synthetic desktop input cannot run while an approval card or prompt is waiting for a person."""
    shell = local_shell()
    task = asyncio.create_task(shell.execute(request("touch marker", tmp_path)))
    approval_id = await wait_pending(shell)
    with pytest.raises(DesktopShellError, match="waiting for local approval"), shell.agent_input():
        pytest.fail("agent input ran while approval was pending")
    shell.decide(approval_id, approved=False)
    with pytest.raises(DesktopShellError, match="denied"):
        await task
    with shell.agent_input():
        pass
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.asyncio
async def test_approval_is_shown_only_after_agent_input_in_progress_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request reaches the approver only once no agent input is in flight that could answer it."""
    monkeypatch.setattr("mindroom.desktop.shell._AGENT_INPUT_SETTLE_SECONDS", 0.01)
    shell = local_shell()
    with shell.agent_input():
        task = asyncio.create_task(shell.execute(request("printf done", tmp_path)))
        for _ in range(20):
            await asyncio.sleep(0.01)
            assert shell.status()["pending"] is None
    shell.decide(await wait_pending(shell), approved=True)
    assert completed_output(await task) == "done"
    await shell.close()


@pytest.mark.asyncio
async def test_approval_waits_until_events_of_the_last_agent_input_have_arrived(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keys posted just before a request arrives may still be in flight, so the prompt appears only later."""
    monkeypatch.setattr("mindroom.desktop.shell._AGENT_INPUT_SETTLE_SECONDS", 0.3)
    shell = local_shell()
    with shell.agent_input():
        pass
    task = asyncio.create_task(shell.execute(request("printf done", tmp_path)))
    for _ in range(10):
        await asyncio.sleep(0.01)
        assert shell.status()["pending"] is None
        # Input arriving during the settle would restart it indefinitely, so it is refused too.
        with pytest.raises(DesktopShellError, match="waiting for local approval"), shell.agent_input():
            pytest.fail("agent input ran while a request was held back")
    shell.decide(await wait_pending(shell), approved=True)
    assert completed_output(await task) == "done"
    await shell.close()


@pytest.mark.asyncio
async def test_settle_delay_follows_the_injected_monotonic_clock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The settle delay is measured on the shell's own monotonic clock, like every other shell deadline."""
    monkeypatch.setattr("mindroom.desktop.shell._AGENT_INPUT_SETTLE_SECONDS", 30.0)
    monotonic = [100.0]
    shell = local_shell(clock=lambda: 100.0, monotonic_clock=lambda: monotonic[0])
    with shell.agent_input():
        pass
    monotonic[0] = 131.0
    task = asyncio.create_task(
        shell.execute(DesktopShellRequest("r1", REQUESTER, AGENT, "printf done", str(tmp_path), 200_000)),
    )
    shell.decide(await wait_pending(shell), approved=True)
    assert completed_output(await task) == "done"
    await shell.close()


@pytest.mark.asyncio
async def test_request_expiring_behind_agent_input_is_never_presented(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request whose approval window closed while it was held back expires without reaching the approver."""
    monkeypatch.setattr("mindroom.desktop.shell._AGENT_INPUT_SETTLE_SECONDS", 0.01)
    monotonic = [100.0]
    shell = local_shell(clock=lambda: 100.0, monotonic_clock=lambda: monotonic[0])
    with shell.agent_input():
        task = asyncio.create_task(
            shell.execute(DesktopShellRequest("r1", REQUESTER, AGENT, "touch marker", str(tmp_path), 101_000)),
        )
        await asyncio.sleep(0.05)
        monotonic[0] = 102.0
    with pytest.raises(DesktopShellError, match="expired"):
        await task
    assert shell.status()["pending"] is None
    assert not (tmp_path / "marker").exists()
    await shell.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["revoke", "close", "expired"])
async def test_pending_shell_can_settle_while_a_sibling_holds_agent_input(tmp_path: Path, outcome: str) -> None:
    """Cancellation, drain, and expiry need not wait for another account's in-flight input."""
    interlock = DesktopApprovalInterlock()
    shell = local_shell(approval_interlock=interlock)
    sibling = local_shell(approval_interlock=interlock)
    lifetime_ms = 250 if outcome == "expired" else 60_000
    command = request("touch marker", tmp_path, lifetime_ms=lifetime_ms)
    with sibling.agent_input():
        task = asyncio.create_task(shell.execute(command))
        await asyncio.sleep(0)
        assert shell.status()["pending"] is None
        async with asyncio.timeout(2):
            if outcome == "revoke":
                shell.revoke()
            elif outcome == "close":
                await shell.close()
            with pytest.raises(DesktopShellError, match="expired" if outcome == "expired" else "did not run"):
                await task
        assert shell.status()["pending"] is None
    assert not (tmp_path / "marker").exists()
    await shell.close()
    await sibling.close()


@pytest.mark.asyncio
async def test_per_controller_grant_and_revoke_isolate_leases_pending_and_handles(tmp_path: Path) -> None:
    """Per-controller grants and revokes never leak auto-approval or kill another controller's handles."""
    shell = local_shell()
    shell.grant(until_revoked=True, controller_key="ctrl-a")
    assert shell.controller_status("ctrl-a")["auto_approve_until_revoked"] is True
    assert shell.controller_status("ctrl-b")["auto_approve_until_revoked"] is False

    # Controller A runs unprompted and opens a background handle.
    req_a = DesktopShellRequest(
        "ra-1",
        REQUESTER,
        AGENT,
        "sleep 30",
        str(tmp_path),
        int(time.time() * 1000) + 60_000,
        1,
        controller_key="ctrl-a",
    )
    res_a = await shell.execute(req_a)
    assert res_a.state == "running"
    assert res_a.handle is not None

    # Controller B is NOT auto-approved; approve one background handle for B.
    req_b1 = DesktopShellRequest(
        "rb-1",
        REQUESTER,
        AGENT,
        "sleep 30",
        str(tmp_path),
        int(time.time() * 1000) + 60_000,
        1,
        controller_key="ctrl-b",
    )
    task_b1 = asyncio.create_task(shell.execute(req_b1))
    shell.decide(await wait_pending(shell), approved=True)
    res_b1 = await task_b1
    assert res_b1.state == "running"
    assert res_b1.handle is not None

    # Same requester/agent on another controller cannot inspect or kill ctrl-a's handle.
    with pytest.raises(DesktopShellError, match="Unknown shell handle"):
        shell.check(REQUESTER, AGENT, res_a.handle, controller_key="ctrl-b")
    with pytest.raises(DesktopShellError, match="Unknown shell handle"):
        shell.kill(REQUESTER, AGENT, res_a.handle, controller_key="ctrl-b")

    # Queue a pending approval for ctrl-b, then revoke ONLY ctrl-a.
    req_b2 = DesktopShellRequest(
        "rb-2",
        REQUESTER,
        AGENT,
        "echo from-b",
        str(tmp_path),
        int(time.time() * 1000) + 60_000,
        5,
        controller_key="ctrl-b",
    )
    task_b2 = asyncio.create_task(shell.execute(req_b2))
    await wait_pending(shell)

    shell.revoke(controller_key="ctrl-a")
    assert shell.controller_status("ctrl-a")["auto_approve_until_revoked"] is False
    assert shell.status()["pending"] is not None
    assert shell.status()["pending"]["request_id"] == "rb-2"
    assert [entry["handle"] for entry in shell.handles(controller_key="ctrl-a")] == []
    assert [entry["handle"] for entry in shell.handles(controller_key="ctrl-b")] == [res_b1.handle]
    assert shell.check(REQUESTER, AGENT, res_b1.handle, controller_key="ctrl-b").state == "running"

    # Now revoking ctrl-b cancels ctrl-b's pending command and kills ctrl-b's handle.
    shell.revoke(controller_key="ctrl-b")
    assert shell.status()["pending"] is None
    with pytest.raises(DesktopShellError, match="did not run"):
        await task_b2
    assert shell.handles() == []

    # Unscoped grant(controller_key=None) never leaks into named controllers; revoke(None) revokes all.
    shell.grant(60)
    assert shell.controller_status("ctrl-a")["auto_approve_remaining_seconds"] == 0
    assert shell.controller_status("ctrl-b")["auto_approve_remaining_seconds"] == 0
    shell.grant(60, controller_key="ctrl-a")
    shell.grant(60, controller_key="ctrl-b")
    shell.revoke()
    assert shell.controller_status("ctrl-a")["auto_approve_remaining_seconds"] == 0
    assert shell.controller_status("ctrl-b")["auto_approve_remaining_seconds"] == 0
    assert shell.status()["auto_approve_remaining_seconds"] == 0
    await shell.close()


@pytest.mark.asyncio
async def test_unapproved_or_invalid_shell_request_does_not_evict_finished_handle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Denied, expired, or invalid-cwd requests never evict an unread finished handle."""
    monkeypatch.setattr("mindroom.desktop.shell._MAX_HANDLES", 2)
    shell = local_shell()
    shell.grant(60)
    finished = await shell.execute(request("echo keep-me", tmp_path, request_id="r1", timeout=1))
    running = await shell.execute(request("sleep 30", tmp_path, request_id="r2", timeout=1))
    assert finished.handle is not None
    assert running.handle is not None
    assert finished.state == "completed"

    # End auto-approval so the next requests require explicit approval.
    shell._leases.clear()

    # Denied request must not evict the finished handle.
    denied_task = asyncio.create_task(shell.execute(request("echo denied", tmp_path, request_id="r3")))
    shell.decide(await wait_pending(shell), approved=False)
    with pytest.raises(DesktopShellError, match="denied"):
        await denied_task
    assert {entry["handle"] for entry in shell.handles()} == {finished.handle, running.handle}

    # Approved request with a nonexistent cwd must not evict the finished handle either.
    bad_cwd_task = asyncio.create_task(
        shell.execute(request("echo bad-cwd", tmp_path / "missing-dir", request_id="r4")),
    )
    shell.decide(await wait_pending(shell), approved=True)
    with pytest.raises(DesktopShellError, match="existing directory"):
        await bad_cwd_task
    assert {entry["handle"] for entry in shell.handles()} == {finished.handle, running.handle}

    # The finished handle's unread output is still intact.
    checked = shell.check(REQUESTER, AGENT, finished.handle)
    assert checked.output.stdout.pread() == b"keep-me\n"
    shell.hand_over(checked)
    await shell.close()


@pytest.mark.asyncio
async def test_shell_approval_does_not_follow_a_request_id_to_another_controller(tmp_path: Path) -> None:
    """Only the second controller's approval ID can run its command or grant it a lease."""
    shell = local_shell()
    try:
        first = asyncio.create_task(shell.execute(request("touch first", tmp_path, controller_key="ctrl-a")))
        old_approval = await wait_pending(shell)
        assert shell.cancel_request(REQUESTER, AGENT, "r1", controller_key="ctrl-a") == "cancelled"
        with pytest.raises(DesktopShellError, match="cancelled before approval"):
            await first

        second = asyncio.create_task(
            shell.execute(request("printf second > second", tmp_path, controller_key="ctrl-b")),
        )
        approval = await wait_pending(shell)
        assert approval != old_approval
        assert shell.status()["pending"]["controller_key"] == "ctrl-b"
        for stale_id in (old_approval, "r1"):
            with pytest.raises(DesktopShellError, match="No matching pending shell command"):
                shell.decide(stale_id, approved=True, auto_approve_until_revoked=True)
        assert not second.done()
        assert not (tmp_path / "second").exists()
        assert shell.controller_status("ctrl-b")["auto_approve_until_revoked"] is False

        shell.decide(approval, approved=True, auto_approve_until_revoked=True)
        assert completed_output(await second) == ""
        assert (tmp_path / "second").read_text() == "second"
        assert not (tmp_path / "first").exists()
        assert shell.controller_status("ctrl-a")["auto_approve_until_revoked"] is False
        assert shell.controller_status("ctrl-b")["auto_approve_until_revoked"] is True
    finally:
        await shell.close()


@pytest.mark.asyncio
async def test_cancel_request_dismisses_pending_approval_and_kills_handle(tmp_path: Path) -> None:
    """cancel_request dismisses a caller's pending approval immediately (never running) or force-kills its handle."""
    shell = local_shell()
    marker = tmp_path / "never-created"
    pending_task = asyncio.create_task(
        shell.execute(request(f"touch {marker}", tmp_path, request_id="req-pending")),
    )
    await wait_pending(shell)

    # Wrong caller or wrong request_id cannot dismiss the pending prompt.
    assert shell.cancel_request("@other:example.org", AGENT, "req-pending") == "not_found"
    assert shell.cancel_request(REQUESTER, AGENT, "req-other") == "not_found"
    assert shell.status()["pending"] is not None

    # Exact caller dismisses the prompt immediately and the command never runs.
    assert shell.cancel_request(REQUESTER, AGENT, "req-pending") == "cancelled"
    assert shell.status()["pending"] is None
    with pytest.raises(DesktopShellError, match="cancelled before approval"):
        await asyncio.wait_for(pending_task, timeout=2)
    assert not marker.exists()

    # After a command starts and returns a handle, cancel_request(request_id=...) force-kills that handle.
    shell.grant(60)
    running = await shell.execute(request("sleep 30", tmp_path, request_id="req-bg", timeout=1))
    assert running.state == "running"
    assert running.handle is not None
    assert shell.cancel_request("@other:example.org", AGENT, "req-bg") == "not_found"
    assert shell.cancel_request(REQUESTER, AGENT, "req-bg") == "killed"
    finished = await check_until_finished(shell, running.handle)
    assert finished.state == "killed"
    assert finished.exit_code == -signal.SIGKILL
    await shell.close()


@pytest.mark.asyncio
async def test_max_runtime_seconds_enforced_locally_and_kills_process_group(tmp_path: Path, pids: Path) -> None:
    """DesktopShell validates max_runtime_seconds, enforces it locally, kills the process group, and sets timed_out."""
    shell = local_shell()
    shell.grant(60)

    for idx, bad_value in enumerate((0, -1, True, float("nan"), float("inf"), "5")):
        with pytest.raises(DesktopShellError, match="max_runtime_seconds"):
            await shell.execute(
                request("echo nope", tmp_path, request_id=f"bad-{idx}", max_runtime_seconds=bad_value),  # type: ignore[arg-type]
            )

    fast = await shell.execute(
        request("printf 'fast'", tmp_path, request_id="fast-ok", timeout=5, max_runtime_seconds=5.0),
    )
    assert fast.state == "completed"
    assert fast.timed_out is False
    assert fast.output.stdout.pread() == b"fast"
    shell.hand_over(fast)

    child_pid_file = pids / "child.pid"
    command = f"sleep 30 & echo $! > {shlex.quote(str(child_pid_file))}; printf 'before\n'; wait"
    started_at = time.monotonic()
    result = await shell.execute(
        request(command, tmp_path, request_id="timed-out", timeout=30, max_runtime_seconds=0.35),
    )
    assert time.monotonic() - started_at < 5.0
    assert result.handle is not None
    finished = result if result.state != "running" else await check_until_finished(shell, result.handle)
    assert finished.state == "killed"
    assert finished.timed_out is True
    assert finished.output.stdout.pread() == b"before\n"
    shell.hand_over(finished)

    # Child process in the same process group must be gone.
    child_pid = int(child_pid_file.read_text().strip())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
    await shell.close()


@pytest.mark.asyncio
async def test_inline_completion_pages_spool_without_registering_in_process_registry(tmp_path: Path) -> None:
    """Inline-finished commands stay pageable via SpoolCapture in DesktopShell without touching ProcessRegistry."""
    shell = local_shell()
    shell.grant(60)
    result = await shell.execute(request("printf 'alpha-beta'; printf 'err1' >&2", tmp_path, request_id="r-inline"))
    assert (result.state, result.exit_code) == ("completed", 0)
    assert result.handle is not None
    assert shell._registry._records == {}
    checked = shell.check(REQUESTER, AGENT, result.handle, offset=6, stderr_offset=0)
    assert checked.output.stdout.pread(6) == b"beta"
    assert checked.output.stderr.pread() == b"err1"
    assert not checked.output.closed
    shell.hand_over(checked)
    assert checked.output.closed
    assert shell.handles() == []
    await shell.close()
