"""Loopback provider wires and strict scope assertions for the room-lock canary."""

from __future__ import annotations

import json
import socket
import sys
from contextlib import contextmanager
from contextvars import Context
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import TYPE_CHECKING

import pytest

from mindroom.config.runtime import validate_config_with_runtime
from mindroom.judgment import evaluator
from mindroom.knowledge import rerank
from mindroom.room_model_policy import RoomModelPolicyViolation, active_lock_policy, strict_outbound_ai_scope
from tests.conftest import test_runtime_paths
from tests.providers.golden_support import streamed_reply
from tests.test_room_model_lock_enforcement import ROOM, _observe

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from types import CodeType

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths


type _Address = str | bytes | tuple[str, int] | tuple[str, int, int, int]


@dataclass
class _Wire:
    calls: list[tuple[str, str | None, int]] = field(default_factory=list)
    text: str = "A violet bicycle"
    status: int = 200
    url: str = ""

    @property
    def base(self) -> str:
        return f"{self.url}/v1"

    @contextmanager
    def serve(self) -> Iterator[_Wire]:
        wire = self

        class Handler(BaseHTTPRequestHandler):
            model: str | None = None

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                data = json.loads(raw) if self.headers.get_content_type() == "application/json" else {}
                self.model = data.get("model")
                status = wire.status
                mime = "application/json"
                if self.path.endswith("/chat/completions") and status == 200:
                    reply = {
                        "id": "chatcmpl-canary",
                        "created": 1,
                        "model": self.model,
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": wire.text},
                                "finish_reason": "stop",
                            },
                        ],
                    }
                    if data.get("stream"):
                        body, mime = streamed_reply(reply).content, "text/event-stream"
                    else:
                        body = json.dumps(reply).encode()
                else:
                    status = 400 if status == 200 else status
                    body = b'{"error":{"message":"canary endpoint rejected request"}}'
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def send_response(self, code: int, message: str | None = None) -> None:
                wire.calls.append((getattr(self, "path", "<malformed>"), self.model, code))
                super().send_response(code, message)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            self.url = f"http://127.0.0.1:{server.server_port}"
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                yield self
            finally:
                server.shutdown()
                thread.join(timeout=2)


@dataclass
class Canary:
    """The forbidden and allowed providers, and their isolated runtime."""

    forbidden: _Wire
    allowed: _Wire
    paths: RuntimePaths

    def config(self, **overrides: object) -> Config:
        """Build a configuration with every external inference route pointed at a wire."""
        a, b = self.forbidden.base, self.allowed.base

        def model(label: str, url: str, **options: object) -> dict[str, object]:
            return {
                "provider": "llama_cpp",
                "id": label,
                "extra_kwargs": {"base_url": url},
                "host": url,
                "context_window": 32_000,
                **options,
            }

        return validate_config_with_runtime(
            {
                "models": {
                    "default": model("cloud-primary", a, provider="openai", api="chat_completions", api_key="fake-key"),
                    "retry": model("cloud-fallback", a, provider="openai", api="chat_completions", api_key="fake-key"),
                    "budget": model("cloud-budget", a, provider="openai", api="chat_completions", api_key="fake-key"),
                    "local": model("local-model", b, fallbacks=["retry"], pricing={"input": 1, "output": 1}),
                },
                "agents": {"general": {"display_name": "General", "rooms": [ROOM], "mid_turn": {"enabled": True}}},
                "defaults": {
                    "tools": [],
                    "thread_summary_first_threshold": 2,
                    "thread_summary_passive": True,
                    "compaction": {"model": "default", "fallback_model": "retry"},
                },
                "memory": {
                    "backend": "file",
                    "search": {"mode": "semantic"},
                    "embedder": {"provider": "openai", "config": {"host": a, "dimensions": 2, "api_key": "fake-key"}},
                    "auto_flush": {"enabled": True, "idle_seconds": 1, "extractor": {"model": "default"}},
                },
                "judgments": {"default": {"provider": "typesafe"}, "decisions": {"provider": "openai_decisions"}},
                "reranker": {"provider": "cohere", "model": "canary-reranker", "api_key": "fake-key"},
                "voice": {"enabled": True, "stt": {"host": a, "api_key": "fake-key"}},
                **overrides,
            },
            self.paths,
        )


@pytest.fixture(name="wires")
def canary_wires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Canary]:
    """Hardcoded services have their endpoint constants redirected, not their clients or guards."""
    with _Wire(text="Forbidden answer").serve() as a, _Wire().serve() as b:
        monkeypatch.setattr(evaluator, "SYSTEM_ONE", replace(evaluator.SYSTEM_ONE, endpoint=f"{a.base}/systemone"))
        monkeypatch.setattr(
            evaluator,
            "OPENAI_DECISIONS",
            replace(evaluator.OPENAI_DECISIONS, endpoint=f"{a.base}/decisions"),
        )
        monkeypatch.setattr(rerank, "_COHERE_RERANK_URL", f"{a.url}/v2/rerank")
        monkeypatch.setattr("mindroom.custom_tools.matrix_voice_message.OPENROUTER_BASE_URL_DEFAULT", a.base)
        # No typo, SDK default, or proxy can route traffic outside the two listeners.
        addresses = {("127.0.0.1", int(wire.url.rsplit(":", 1)[1])) for wire in (a, b)}
        escaped: list[object] = []
        connect, lookup = socket.socket.connect, socket.getaddrinfo

        def confined(sock: socket.socket, address: _Address) -> None:
            if sock.family in {socket.AF_INET, socket.AF_INET6} and address not in addresses:
                escaped.append(address)
                msg = f"Network escaped the canary: {address}"
                raise AssertionError(msg)
            connect(sock, address)

        def resolve(
            host: str | bytes | None,
            port: str | int | None,
            family: int = 0,
            kind: int = 0,
            proto: int = 0,
            flags: int = 0,
        ) -> list[tuple[int, int, int, str, _Address]]:
            if (host, port) not in addresses:
                escaped.append((host, port))
                msg = f"DNS escaped the canary: {host}:{port}"
                raise AssertionError(msg)
            return lookup(host, port, family, kind, proto, flags)

        monkeypatch.setattr(socket.socket, "connect", confined)
        monkeypatch.setattr(socket, "getaddrinfo", resolve)
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("OPENAI_BASE_URL", a.base)
        paths = test_runtime_paths(tmp_path)
        paths = replace(
            paths,
            process_env={
                **paths.process_env,
                "OPENAI_API_KEY": "fake-key",
                "OPENAI_BASE_URL": a.base,
                "TYPESAFE_API_KEY": "fake-key",
            },
        )
        yield Canary(a, b, paths)
        assert escaped == []


@pytest.fixture(name="locked")
def locked_canary(wires: Canary) -> Iterator[Canary]:
    """Observe strict exceptions at their raise site, including exceptions caught by subsystems."""
    monitoring = sys.monitoring
    # Tests/coverage may occupy other monitoring IDs. Use one currently free slot.
    tool_id = next(value for value in range(6) if monitoring.get_tool(value) is None)
    violations: list[str] = []

    def on_raise(code: CodeType, _offset: int, exc: BaseException) -> None:
        if code is active_lock_policy.__code__ and isinstance(exc, RoomModelPolicyViolation):
            violations.append(str(exc))

    monitoring.use_tool_id(tool_id, "room-lock-canary")
    monitoring.register_callback(tool_id, monitoring.events.RAISE, on_raise)
    monitoring.set_events(tool_id, monitoring.events.RAISE)
    try:
        with strict_outbound_ai_scope(True):
            # Prove the monitor catches one even if the caller consumes it.
            with pytest.raises(RoomModelPolicyViolation, match="Unscoped"):
                Context().run(active_lock_policy)
            assert len(violations) == 1
            violations.clear()
            _observe(wires.paths, ["local"])
            yield wires
    finally:
        monitoring.set_events(tool_id, 0)
        monitoring.register_callback(tool_id, monitoring.events.RAISE, None)
        monitoring.free_tool_id(tool_id)
    assert violations == []
    assert wires.forbidden.calls == []
