"""Detached worker entry point for `mindroom headless run --detach`."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.cli.headless_runs import (
    ACTIVE,
    Launch,
    Run,
    discard_session,
    publish_start,
    read_json,
    reconcile_abandoned_run,
    run_exit_code,
    status_run,
    write_json,
)
from mindroom.cli.headless_turn import Request, execute_turn
from mindroom.file_locks import try_exclusive_file_lock
from mindroom.logging_config import use_library_logging

if TYPE_CHECKING:
    from typing import TextIO

__all__ = ["detach_run"]


def _interrupt_startup(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def _stop_worker(worker: subprocess.Popen[bytes]) -> None:
    for signum, grace in ((signal.SIGINT, 1), (signal.SIGTERM, 5)):
        worker.send_signal(signum)
        try:
            worker.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            continue
        return
    worker.kill()
    worker.wait()


def _interrupted_run(directory: Path, pending: Run) -> Run:
    interrupted = {
        "status": "finished",
        "ok": False,
        "stop_reason": "interrupted",
        "error": {"type": "interrupted", "message": "Turn interrupted."},
    }
    if not directory.is_dir():
        # Failed publication already removed the new session; don't recreate it when locking.
        pending.update(interrupted, session_id=None, events_path=None)
        return pending
    path = directory / "run.json"
    if (lock := try_exclusive_file_lock(directory / "lock")) is None:
        return read_json(path)
    with lock:
        run = read_json(path) if path.is_file() else {}
        if run.get("turn", 0) < pending["turn"]:
            # The starting snapshot was never published. Leave a prior turn untouched.
            pending.update(interrupted, events_path=None)
            if not run:
                discard_session(directory, pending)
            return pending
        if run["turn"] != pending["turn"]:
            return reconcile_abandoned_run(directory, run)
        (directory / "turn_request.json").unlink(missing_ok=True)
        if run["status"] not in ACTIVE | {"lost"}:
            return run
        run.update(interrupted)
        if events_path := run["events_path"]:
            fd = os.open(events_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as events:
                print(json.dumps({"type": "result", **run}, allow_nan=False), file=events)
        write_json(path, run)
        return run


def detach_run(  # noqa: C901, PLR0912 - one owner for publication, handoff, and interruption.
    directory: Path,
    lock: TextIO,
    request: Request,
    run: Run,
    *,
    new_launch: Launch | None,
) -> tuple[Run, int]:
    """Transfer the open-file description to a worker without an unlock gap."""
    turn = run["turn"]
    request_path = directory / "turn_request.json"
    ready_r, ready_w = os.pipe()
    worker = None
    published = False
    with os.fdopen(ready_r, "rb") as ready:
        previous = signal.signal(signal.SIGTERM, _interrupt_startup)
        try:
            try:
                publish_start(directory, run, new_launch)
                published = True
                write_json(request_path, asdict(request))
                fd = os.open(directory / "worker.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "ab") as log:
                    worker = subprocess.Popen(
                        [
                            sys.executable,
                            "-P",
                            "-m",
                            "mindroom.cli.headless_worker",
                            str(directory),
                            "--lock-fd",
                            str(lock.fileno()),
                            "--ready-fd",
                            str(ready_w),
                        ],
                        start_new_session=True,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        pass_fds=(lock.fileno(), ready_w),
                        close_fds=True,
                    )
            finally:
                os.close(ready_w)
                # Never explicitly unlock: the child inherited *this* description.
                lock.close()
            message = json.load(ready)
        except (ValueError, OSError):
            if not published:
                raise
            if worker is not None:
                worker.wait()
            return status_run(directory), 1
        except BaseException as exc:
            ready.close()
            if worker is not None:
                _stop_worker(worker)
            if not isinstance(exc, KeyboardInterrupt):
                raise
            message = None
        finally:
            signal.signal(signal.SIGTERM, previous)
    if message is None:
        run = _interrupted_run(directory, run)
    else:
        assert worker is not None
        if message["ok"]:
            worker.poll()
            return message["run"], 0
        worker.wait()
        run = message["result"]
    if (
        new_launch is not None
        and run["status"] == "rejected"
        and (cleanup := try_exclusive_file_lock(directory / "lock")) is not None
    ):
        with cleanup:
            if read_json(directory / "run.json")["turn"] == run["turn"] == turn:
                discard_session(directory, run)
    return run, run_exit_code(run)


def _main() -> int:
    """Run one turn while retaining the inherited lock until publication completes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--lock-fd", type=int, required=True)
    parser.add_argument("--ready-fd", type=int, required=True)
    args = parser.parse_args()
    os.set_inheritable(args.lock_fd, False)
    os.set_inheritable(args.ready_fd, False)
    with os.fdopen(args.lock_fd, "rb"), os.fdopen(args.ready_fd, "w", encoding="utf-8") as pipe:
        request_path = args.directory / "turn_request.json"
        request = Request(**read_json(request_path))
        request_path.unlink()
        launch = Launch(**read_json(args.directory / "session.json"))
        run = read_json(args.directory / "run.json")
        use_library_logging()
        logging.basicConfig(level=request.log_level)

        def emit(record: Run) -> None:
            if record["type"] != "run_started":
                return
            try:
                with pipe:
                    json.dump({"ok": True, "run": dict(run)}, pipe)
            except OSError as exc:
                # No one received the handoff. Unwind startup before dispatching any model work.
                raise asyncio.CancelledError from exc

        run = asyncio.run(execute_turn(args.directory, run, launch, request, emit=emit))
        if not pipe.closed:
            with suppress(BrokenPipeError), pipe:
                json.dump({"ok": False, "result": run}, pipe)
        return run_exit_code(run)


if __name__ == "__main__":
    raise SystemExit(_main())
