"""An in-memory Daytona SDK boundary shared by approval recovery tests."""

from __future__ import annotations

import base64
import shlex
from types import SimpleNamespace
from typing import TYPE_CHECKING

from mindroom.tools.daytona import daytona_tools

if TYPE_CHECKING:
    import pytest


class FakeSandbox:
    """Keep remote files separate for each sandbox, independent of agent builds."""

    def __init__(self, sandbox_id: str) -> None:
        self.id = sandbox_id
        self.state = "started"
        self.process = self
        self.files: dict[str, str] = {}
        self.directories = {"/home/daytona", "/home/daytona/project"}

    def exec(self, command: str, cwd: str | None = None) -> SimpleNamespace:
        """Interpret the toolkit's filesystem commands without running a shell."""
        result = ""
        match shlex.split(command):
            case ["test", "-d", path, "&&", "echo", yes, "||", "echo", no]:
                result = yes if path in self.directories else no
            case ["mkdir", "-p", path]:
                self.directories.add(path)
            case ["printf", "%s", encoded, "|", "base64", "-d", ">", path]:
                self.files[path] = base64.b64decode(encoded).decode()
            case ["rm", _, path]:
                self.files.pop(path, None)
            case ["cat", path]:
                return SimpleNamespace(exit_code=int(path not in self.files), result=self.files.get(path, "not found"))
            case ["pwd"]:
                result = cwd or "/home/daytona"
            case _:
                msg = f"Unexpected Daytona command: {command}"
                raise AssertionError(msg)
        return SimpleNamespace(exit_code=0, result=result)


class FakeDaytona:
    """Use one fake remote across independently built Daytona toolkits."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sandboxes: dict[str, FakeSandbox] = {}
        self.created: list[str] = []
        self.lookups: list[str] = []
        monkeypatch.setattr(daytona_tools(), "_get_client", lambda _toolkit: self)

    def add_sandbox(self, sandbox_id: str) -> FakeSandbox:
        """Seed an existing sandbox without counting it as an SDK creation."""
        sandbox = FakeSandbox(sandbox_id)
        self.sandboxes[sandbox_id] = sandbox
        return sandbox

    def create(self, _params: object, *, timeout: int) -> FakeSandbox:
        """Record each SDK creation and make it available for later lookup."""
        del timeout
        sandbox_id = f"auto{len(self.created) + 1}"
        self.created.append(sandbox_id)
        return self.add_sandbox(sandbox_id)

    def get(self, sandbox_id: str) -> FakeSandbox:
        """Look up an existing sandbox, raising if it no longer exists."""
        self.lookups.append(sandbox_id)
        return self.sandboxes[sandbox_id]

    def start(self, sandbox: FakeSandbox, *, timeout: int) -> None:
        """Start a stopped sandbox."""
        del timeout
        sandbox.state = "started"
