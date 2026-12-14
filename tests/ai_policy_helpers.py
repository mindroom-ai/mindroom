"""Tripwires for AI-policy tests that must not reach outbound transports or SDK setup."""

from __future__ import annotations

import socket
from typing import Never

import httpx
import httpx2
import pytest

import mindroom.embeddings.signatures as embedder_signatures
import mindroom.memory.config as memory_module
import mindroom.providers.claude_code.builder as claude_builder
import mindroom.providers.github_copilot.builder as copilot_builder
from mindroom.tool_system import dependencies


@pytest.fixture
def forbid_outbound_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail each prohibited call and keep evidence even when a caller catches its error."""
    calls: list[str] = []

    def tripwire(name: str) -> Never:
        calls.append(name)
        raise AssertionError(name)

    for package in (httpx, httpx2):
        name = package.__name__

        def send(*_args: object, _name: str = name, **_kwargs: object) -> Never:
            tripwire(f"{_name}.Client.send")

        async def asend(*_args: object, _name: str = name, **_kwargs: object) -> Never:
            tripwire(f"{_name}.AsyncClient.send")

        monkeypatch.setattr(package.Client, "send", send)
        monkeypatch.setattr(package.AsyncClient, "send", asend)
    monkeypatch.setattr(socket, "create_connection", lambda *_a, **_kw: tripwire("socket.create_connection"))
    for module in (dependencies, memory_module, claude_builder, copilot_builder, embedder_signatures):
        monkeypatch.setattr(module, "ensure_optional_deps", lambda *_a, **_kw: tripwire("ensure_optional_deps"))
    monkeypatch.setattr(
        copilot_builder,
        "configured_copilot_token",
        lambda *_a, **_kw: tripwire("Copilot token lookup"),
    )
    return calls
