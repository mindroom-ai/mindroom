"""A scripted Copilot runtime speaking SDK 2.0.4's Content-Length JSON-RPC over stdio.

No Copilot code is imported in this child. The test process uses the installed SDK for
spawning, encoding options, event parsing, and dispatching real tool and permission callbacks.
"""

from __future__ import annotations

import json
import os
import signal
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

MODEL_ID = "copilot-invented-1"
TOKEN = "synthetic-integration-token"  # noqa: S105 - never a real credential
FOREIGN_ENV = "MINDROOM_FAKE_UNRELATED_VALUE"
_TIMESTAMP = "2026-01-01T00:00:00.000Z"
MODEL = {
    "id": MODEL_ID,
    "name": "Invented Copilot model",
    "capabilities": {
        "supports": {"vision": True, "toolCalls": True, "reasoningEffort": True},
        "limits": {"max_context_window_tokens": 8192, "max_prompt_tokens": 7168, "max_output_tokens": 1024},
    },
    "policy": {"state": "enabled"},
    "supportedReasoningEfforts": ["low", "medium", "high"],
    "defaultReasoningEffort": "medium",
}


def auto_metadata(*, enabled: bool) -> dict[str, object]:
    """Return the runtime's typed wire shape for an account's Auto tiers."""
    return {
        "defaultTier": "balance",
        "tiers": [
            {
                "id": tier,
                "type": "auto",
                "displayName": tier.capitalize(),
                "description": f"Synthetic {tier} tier",
                "status": {"enabled": tier == "balance" and enabled},
            }
            for tier in ("fast", "balance")
        ],
    }


def _read() -> dict[str, Any] | None:
    header = sys.stdin.buffer.readline()
    if not header:
        return None
    name, length = header.decode("ascii").strip().split(":", 1)
    assert name.lower() == "content-length"
    assert sys.stdin.buffer.readline() == b"\r\n"
    return json.loads(sys.stdin.buffer.read(int(length)))


def _write(payload: dict[str, Any]) -> None:
    body = json.dumps({"jsonrpc": "2.0", **payload}, ensure_ascii=False).encode()
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    sys.stdout.buffer.flush()


class Runtime:
    """One fake stdio process, with one runtime session at a time."""

    def __init__(self, root: Path) -> None:
        self.scenario = json.loads((root / "scenario.json").read_text())
        self.log_path = root / "wire.jsonl"
        self.session_id = ""
        self.default_inventory: list[dict[str, Any]] = []
        self.pending: dict[str, str] = {}
        self.results: dict[str, str] = {}
        self.turn: dict[str, Any] = {}
        self.turn_index = 0
        self.model = MODEL_ID
        self.last_event_id: str | None = None

    def log(self, kind: str, **fields: object) -> None:
        """Append one observation without logging arbitrary environment keys or auth values."""
        line = json.dumps({"kind": kind, "pid": os.getpid(), **fields}).encode() + b"\n"
        fd = os.open(self.log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)

    def event(self, event_type: str, **data: object) -> None:
        """Deliver one generated SDK session event to the active session."""
        event_id = str(uuid4())
        self.log("event", type=event_type, data=data)
        _write(
            {
                "method": "session.event",
                "params": {
                    "sessionId": self.session_id,
                    "event": {
                        "type": event_type,
                        "id": event_id,
                        "parentId": self.last_event_id,
                        "timestamp": _TIMESTAMP,
                        "data": data,
                    },
                },
            },
        )
        self.last_event_id = event_id

    def answer(
        self,
        request_id: int,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        code: int = -32000,
    ) -> None:
        """Complete one JSON-RPC request."""
        if error is not None:
            _write({"id": request_id, "error": {"code": code, "message": error}})
        else:
            _write({"id": request_id, "result": result or {}})

    def usage(self, field: str, *, suffix: str) -> None:
        """Emit model-call usage, not a running total across calls."""
        if usage := self.turn.get(field):
            self.event("assistant.usage", model=self.model, apiCallId=f"call-{self.turn_index}-{suffix}", **usage)

    def message(self, pieces: list[str], *, suffix: str, **fields: object) -> None:
        """Emit deltas and their canonical final message, like a streaming runtime."""
        message_id = f"assistant-{self.turn_index}-{suffix}"
        for piece in pieces:
            self.event("assistant.message_delta", messageId=message_id, deltaContent=piece)
        self.event(
            "assistant.message",
            messageId=message_id,
            content="".join(pieces),
            model=self.model,
            turnId=str(self.turn_index),
            **fields,
        )

    def finish_turn(self) -> None:
        """Finish the open turn, echoing actual result text rather than hardcoding it."""
        self.usage("final_usage", suffix="final")
        if "final" in self.turn:
            final = [piece.format(**self.results) for piece in self.turn["final"]]
            self.message(final, suffix="final")
        self.event("assistant.turn_end", turnId=str(self.turn_index), model=self.model)
        self.event("session.idle")

    def start_turn(self, request_id: int, params: dict[str, Any]) -> None:  # noqa: C901, PLR0912
        """Start the next scripted send, optionally leaving it waiting on SDK callbacks."""
        turns = self.scenario["turns"]
        self.turn_index = sum(
            entry.get("method") == "session.send" for entry in map(json.loads, self.log_path.read_text().splitlines())
        )
        assert 0 < self.turn_index <= len(turns), "Unexpected extra inference request"
        self.turn = turns[self.turn_index - 1]
        if error := self.turn.get("send_error"):
            self.answer(request_id, error=error["message"], code=error["code"])
            return
        self.answer(request_id, result={"messageId": str(uuid4())})
        if (user := self.turn.get("user_message", {})) is not None:
            omitted = self.turn.get("absent_blob")
            attachments = [item for item in params.get("attachments") or () if item["displayName"] != omitted]
            self.event(
                "user.message",
                **{
                    "content": params["prompt"],
                    "clientTurnId": params.get("clientTurnId"),
                    "attachments": attachments,
                    **user,
                },
            )
        if error := self.turn.get("session_error"):
            self.event("session.error", **error)
            return
        self.pending.clear()
        self.results.clear()
        turn_id = str(self.turn_index)
        self.event("assistant.turn_start", turnId=turn_id, model=self.model)
        self.usage("usage", suffix="initial")
        reasoning_id = f"reason-{turn_id}"
        if reasoning := self.turn.get("reasoning"):
            for piece in reasoning:
                self.event("assistant.reasoning_delta", reasoningId=reasoning_id, deltaContent=piece)
            self.event("assistant.reasoning", reasoningId=reasoning_id, content="".join(reasoning), turnId=turn_id)
        calls = self.turn.get("calls", [])
        tool_requests = [
            {"toolCallId": call_id, "name": "lookup", "arguments": {"key": key}, "type": "function"}
            for call_id, key in calls
        ]
        announce_late = self.turn.get("announce_late", False)
        if not announce_late:
            self.message(self.turn.get("text", []), suffix="initial", toolRequests=tool_requests)
        if self.turn.get("crash"):
            self.log("crash")
            raise SystemExit(23)
        if self.turn.get("permission"):
            self.event(
                "permission.requested",
                requestId="shell-permission",
                permissionRequest={
                    "kind": "shell",
                    "fullCommandText": "echo synthetic",
                    "intention": "Test approval required",
                    "commands": [{"identifier": "echo", "readOnly": True}],
                    "hasWriteFileRedirection": False,
                    "canOfferSessionApproval": False,
                    "possiblePaths": [],
                    "possibleUrls": [],
                },
            )
        elif calls:
            for idx, (call_id, key) in reversed(list(enumerate(calls))):
                start = {"toolCallId": call_id, "toolName": "lookup", "arguments": {"key": key}}
                rpc_id = f"external-{call_id}"
                self.pending[rpc_id] = call_id
                # Exercise both orderings without relying on when the SDK schedules its callback task.
                if idx % 2:
                    self.event("tool.execution_start", **start, turnId=turn_id)
                self.event("external_tool.requested", **start, requestId=rpc_id, sessionId=self.session_id)
                if not idx % 2:
                    self.event("tool.execution_start", **start, turnId=turn_id)
            if announce_late:
                self.message(self.turn.get("text", []), suffix="initial", toolRequests=tool_requests)
        else:
            self.finish_turn()

    def dispatch(self, request: dict[str, Any]) -> None:  # noqa: C901, PLR0912, PLR0915
        """Reply to the narrow set of methods used by the installed SDK and adapter."""
        method = request["method"]
        request_id = request["id"]
        params = request.get("params", {})
        # The SDK may generate a connection token. No auth-bearing field is needed as an assertion here.
        logged = {key: value for key, value in params.items() if key not in {"token", "githubClientSecret"}}
        if github := logged.get("github"):
            logged["github"] = {key: github[key] for key in ("interactiveUser", "telemetryEnabled") if key in github}
        self.log("rpc", method=method, params=logged)
        match method:
            case "connect":
                self.answer(request_id, result={"ok": True, "protocolVersion": 4, "version": "0.0.0-fake"})
            case "auth.getStatus":
                self.answer(
                    request_id,
                    result=self.scenario.get(
                        "auth",
                        {
                            "isAuthenticated": True,
                            "authType": "token" if "--no-auto-login" in sys.argv else "user",
                            "host": "https://github.com",
                            "login": "invented-user",
                        },
                    ),
                )
            case "models.list":
                if error := self.scenario.get("models_error"):
                    self.answer(request_id, error=error, code=403)
                else:
                    catalog = {"models": self.scenario.get("models", [MODEL])}
                    if "auto" in self.scenario:
                        catalog["auto"] = self.scenario["auto"]
                    self.answer(request_id, result=catalog)
            case "session.create":
                self.session_id = params.get("sessionId", str(uuid4()))
                self.last_event_id = None
                self.model = params.get("model", MODEL_ID)
                self.default_inventory = [
                    {"name": tool["name"], "description": tool["description"]}
                    for tool in params.get("tools", {}).get("definitions", [])
                ]
                self.answer(request_id, result={"sessionId": self.session_id})
            case "session.options.update":
                self.answer(request_id, result={"success": True, "pluginHookCount": 0})
            case "session.tools.initializeAndValidate":
                self.answer(request_id)
            case "session.tools.getCurrentMetadata":
                self.answer(request_id, result={"tools": self.scenario.get("inventory", self.default_inventory)})
            case "session.send":
                if error := self.scenario.get("send_error"):
                    self.answer(request_id, error=error["message"], code=error["code"])
                    return
                assert params["sessionId"] == self.session_id
                self.start_turn(request_id, params)
            case "session.tools.handlePendingToolCall":
                assert params["sessionId"] == self.session_id
                if self.turn.get("stale_result"):
                    self.answer(request_id, result={"success": False})
                    return
                rpc_id = params["requestId"]
                call_id = self.pending.pop(rpc_id)
                result = params["result"]
                self.results[call_id] = result["textResultForLlm"]
                self.answer(request_id, result={"success": True})
                self.event("external_tool.completed", requestId=rpc_id)
                success = "error" not in params and (
                    not isinstance(result, dict) or result.get("resultType") != "failure"
                )
                self.event("tool.execution_complete", toolCallId=call_id, success=success)
                if not self.pending:
                    self.finish_turn()
            case "session.permissions.handlePendingPermissionRequest":
                assert params["sessionId"] == self.session_id
                self.answer(request_id, result={"success": True})
                self.finish_turn()
            case "session.delete" | "session.abort" | "session.detach":
                self.answer(request_id, result={"success": True})
            case "runtime.shutdown":
                assert params == {}
                # Acknowledge cleanup; the SDK closes stdin to finish the process.
                self.answer(request_id)
            case _:
                self.answer(request_id, error=f"Fake runtime does not implement {method}", code=-32601)

    def run(self) -> None:
        """Run until the SDK stops the process or the scenario simulates a crash."""
        token = os.environ.get("COPILOT_SDK_AUTH_TOKEN")
        self.log(
            "spawn",
            args=sys.argv[1:],
            cwd=str(Path.cwd()),
            sdk_token_matches=token == TOKEN,
            sdk_token_present=token is not None,
            foreign_env_present=FOREIGN_ENV in os.environ,
            ambient_github_token_present="GITHUB_TOKEN" in os.environ,
            path_nonempty=bool(os.environ.get("PATH")),
            home=os.environ.get("HOME"),
            xdg_config_home=os.environ.get("XDG_CONFIG_HOME"),
            copilot_home=os.environ.get("COPILOT_HOME"),
            disable_keytar=os.environ.get("COPILOT_DISABLE_KEYTAR") == "1",
        )
        try:
            while (request := _read()) is not None:
                self.dispatch(request)
        finally:
            self.log("exit")


def _stop(_signal: int, _frame: object) -> None:
    raise SystemExit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    Runtime(Path(__file__).parent).run()
