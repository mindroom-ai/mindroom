"""Primary X11 screen capture and isolated native desktop input."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import suppress
from typing import TYPE_CHECKING, cast

from mindroom.desktop.os_safety import DesktopGUIError, DesktopInputOutcomeUnknownError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import IO

    from PIL.Image import Image

__all__ = ["X11Input"]

_WORKER_LOST = "The X11 input helper exited before reporting the outcome. Re-observe before retrying."


def _display_name() -> str:
    if not (display := os.environ.get("DISPLAY")):
        msg = "Desktop input and capture require DISPLAY on an active X11 session."
        raise DesktopGUIError(msg)
    return display


def _send(stream: IO[str], message: object, lost: type[DesktopGUIError]) -> None:
    try:
        print(json.dumps(message), file=stream, flush=True)
    except BrokenPipeError as exc:
        raise lost(_WORKER_LOST) from exc


def _run(
    operation: str,
    *args: object,
    guard: tuple[str, Callable[..., object]] | None = None,
    **kwargs: object,
) -> object:
    _display_name()
    # A dead input worker cannot tell us whether it already sent events; a reported preflight error can.
    lost = DesktopGUIError if operation in {"screen_size", "cursor_position"} else DesktopInputOutcomeUnknownError
    # XSetErrorHandler does not cover connection loss. Keep Xlib out of the bridge process,
    # but run the live safety checks in the bridge just before the worker sends input.
    try:
        worker = subprocess.Popen(
            [sys.executable, "-P", "-m", "mindroom.desktop._x11_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            bufsize=1,
            start_new_session=True,  # Let a terminal hangup reach input cleanup via the bridge pipe.
        )
    except OSError as exc:
        msg = "Could not start the X11 input helper."
        raise DesktopGUIError(msg) from exc
    with worker:
        assert worker.stdin is not None
        assert worker.stdout is not None
        try:
            _send(worker.stdin, [operation, args, kwargs, guard[0] if guard is not None else None], lost)
            for line in worker.stdout:
                kind, payload = json.loads(line)
                if kind == "result":
                    return payload
                if kind == "unknown":
                    raise DesktopInputOutcomeUnknownError(payload)
                if kind == "error":
                    raise DesktopGUIError(payload)
                if kind != "guard" or guard is None:
                    break
                try:
                    if payload is None:
                        guard[1]()
                    else:
                        guard[1](tuple(payload))
                except BaseException:
                    # Let the child unwind any held input before the context manager reaps it.
                    with suppress(DesktopGUIError):
                        _send(worker.stdin, False, lost)
                    raise
                _send(worker.stdin, True, lost)
        finally:
            with suppress(BrokenPipeError):
                worker.stdin.close()
    raise lost(_WORKER_LOST)


class X11Input:
    """Primary-screen capture and input for X11."""

    def screen_size(self) -> tuple[int, int]:
        """Return the X11 screen size in pixels."""
        width, height = cast("list[int]", _run("screen_size"))
        return width, height

    def cursor_position(self) -> tuple[int, int]:
        """Return the cursor's root-window position."""
        x, y = cast("list[int]", _run("cursor_position"))
        return x, y

    def move(self, x: int, y: int) -> None:
        """Move the cursor on the X11 screen."""
        _run("move", x, y)

    def click(
        self,
        x: int,
        y: int,
        *,
        button: str,
        count: int,
        modifiers: Sequence[str] = (),
        check: Callable[[tuple[int, int]], None] | None = None,
    ) -> None:
        """Click with optional modifiers, releasing only successfully pressed keys and buttons."""
        _run(
            "click",
            x,
            y,
            button=button,
            count=count,
            modifiers=modifiers,
            guard=("check", check) if check is not None else None,
        )

    def drag(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        *,
        duration: float,
        before_press: Callable[[], object],
    ) -> None:
        """Move to the start, revalidate, then drag with a guaranteed button release attempt."""
        _run("drag", start, end, duration=duration, guard=("before_press", before_press))

    def scroll(self, x: int, y: int, *, clicks: int, horizontal: bool) -> None:
        """Scroll via X11 wheel buttons."""
        _run("scroll", x, y, clicks=clicks, horizontal=horizontal)

    def keypress(self, keys: Sequence[str], *, before_deliver: Callable[[], None] | None = None) -> None:
        """Resolve a normalized chord before sending any key-downs."""
        _run("keypress", keys, guard=("before_deliver", before_deliver) if before_deliver is not None else None)

    def type_text(self, text: str, *, before_chunk: Callable[[], None] | None = None) -> None:
        """Validate all text against the active layout before emitting bounded chunks."""
        _run("type_text", text, guard=("before_chunk", before_chunk) if before_chunk is not None else None)

    def capture(self) -> Image:
        """Capture with Pillow's XCB backend, never a screenshot subprocess."""
        from PIL import Image, ImageGrab  # noqa: PLC0415

        display = _display_name()
        if not getattr(Image.core, "HAVE_XCB", False):
            msg = "X11 desktop capture requires Pillow built with XCB support."
            raise DesktopGUIError(msg)
        try:
            return ImageGrab.grab(xdisplay=display)
        except OSError as exc:
            msg = "Could not capture the X11 DISPLAY with Pillow/XCB."
            raise DesktopGUIError(msg) from exc
