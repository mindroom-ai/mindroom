"""Tests for the Claude Agent SDK-backed persistent session tool."""

from __future__ import annotations

import asyncio
import contextvars
import json
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast, get_type_hints

import httpx
import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    CLIJSONDecodeError,
    ProcessError,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ToolResultBlock,
    UserMessage,
)

import mindroom.tools  # noqa: F401
from mindroom import claude_sdk_process
from mindroom import claude_sdk_process as process_module
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools import claude_agent as claude_agent_module
from mindroom.helper_usage import helper_usage_context
from mindroom.history.session_context import load_scope_session
from mindroom.message_target import MessageTarget
from mindroom.plugin_api import get_tool_by_name, get_tool_runtime_context, toolkit_functions
from mindroom.runtime_shutdown import run_process_shutdown_closers
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import DetachedRequesterContext, tool_runtime_context
from mindroom.tool_system.tool_function import ToolFunction
from mindroom.tool_system.toolkit_builder import build_agent_toolkit
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.usage.stats import collect_admin_usage
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.history_helpers import _forced_compaction_context, _session
from tests.runtime_fixture_helpers import (
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
)
from tests.runtime_fixture_helpers import test_runtime_paths as _test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Coroutine, Iterator

    from claude_agent_sdk import Message

    from mindroom.constants import RuntimePaths


_TEST_STATE_ROOT = Path("/synthetic/agent-state")
_TEST_CONFIG = Config(agents={"coder": AgentConfig(display_name="Synthetic coder")})
_shared_tools = partial(
    claude_agent_module.ClaudeAgentTools,
    agent_name="coder",
    agent_state_root=_TEST_STATE_ROOT,
    runtime_config=_TEST_CONFIG,
)


@contextmanager
def _as_agent(agent_name: str, *, model_id: str | None = None) -> Iterator[None]:
    """Run tool calls as one agent's reply, on a configured model when ``model_id`` is given."""
    config = Config(models={"reply": ModelConfig(provider="anthropic", id=model_id)}) if model_id else Config()
    context = make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget.resolve(room_id="!room:localhost", thread_id=None, reply_to_event_id=None),
        requester_id="@user:localhost",
        client=make_matrix_client_mock(),
        config=config,
        runtime_paths=resolve_runtime_paths(config_path=Path("config.yaml"), process_env={}),
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
        active_model_name="reply" if model_id else None,
    )
    with tool_runtime_context(context):
        yield


@dataclass
class _FakeClaudeSDKClient:
    """Minimal ClaudeSDKClient test double: one message stream, which each prompt's reply joins."""

    options: Any

    instances: ClassVar[list[_FakeClaudeSDKClient]] = []

    def __post_init__(self) -> None:
        self.connected = False
        self.interrupted = False
        self.queries: list[str] = []
        self.prompt_ids: list[str] = []
        self.set_models: list[str | None] = []
        self.model = self.options.model
        self.query_models: list[str | None] = []
        self.stream: asyncio.Queue[Message] = asyncio.Queue()
        _FakeClaudeSDKClient.instances.append(self)

    async def connect(self) -> None:
        self.connected = True

    async def set_model(self, model: str | None = None) -> None:
        self.set_models.append(model)
        self.model = model

    async def query(self, prompt: AsyncIterable[dict[str, Any]], session_id: str = "default") -> None:  # noqa: ARG002
        """Record the prompt the tool sends as one stream-json user message, and send its reply."""
        [frame] = [frame async for frame in prompt]
        self.queries.append(frame["message"]["content"])
        self.prompt_ids.append(frame["uuid"])
        self.query_models.append(self.model)
        for message in await self._reply():
            await self.stream.put(message)

    def _echo(self, index: int = -1) -> UserMessage:
        """Return Claude Code's replay of a prompt, the newest by default, which arrives inside the turn that uses it."""
        return UserMessage(content=self.queries[index], uuid=self.prompt_ids[index])

    async def _reply(self) -> list[Message]:
        """Return the messages Claude Code sends for the newest prompt."""
        return self._answer(f"Echo: {self.queries[-1]}")

    def _answer(self, text: str) -> list[Message]:
        """Return the newest prompt's echo, then ``text`` as its answer, and the turn's result."""
        return [
            self._echo(),
            AssistantMessage(content=[TextBlock(text=text)], model="claude-sonnet"),
            ResultMessage(
                subtype="success",
                duration_ms=1,
                duration_api_ms=1,
                is_error=False,
                num_turns=1,
                session_id="claude-session-123",
                total_cost_usd=0.0012,
            ),
        ]

    async def receive_messages(self) -> AsyncGenerator[Message]:
        while True:
            yield await self.stream.get()

    async def interrupt(self) -> None:
        self.interrupted = True

    async def disconnect(self) -> None:
        # Like the SDK's, which waits for Claude Code to exit, so other tasks run meanwhile.
        await asyncio.sleep(0)
        self.connected = False


def _claude_response(
    model: str,
    message_id: str,
    input_tokens: int,
    *,
    cache_reads: int = 0,
    cache_writes: int = 0,
    text: str = "Fixed it",
    parent_tool_use_id: str | None = None,
) -> AssistantMessage:
    """Return one Claude Code message; its output count is the placeholder reported when the response starts."""
    return AssistantMessage(
        content=[TextBlock(text=text)],
        model=model,
        parent_tool_use_id=parent_tool_use_id,
        usage={
            "input_tokens": input_tokens,
            "output_tokens": 1,
            "cache_read_input_tokens": cache_reads,
            "cache_creation_input_tokens": cache_writes,
        },
        message_id=message_id,
    )


def _claude_result(output_tokens: int, *, input_tokens: int = 0, cache_reads: int = 0) -> ResultMessage:
    """Return a turn's result, whose usage covers its main conversation and whose model usage is a running total."""
    return ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="claude-session-123",
        total_cost_usd=0.02,
        usage={"input_tokens": input_tokens, "output_tokens": output_tokens, "cache_read_input_tokens": cache_reads},
        model_usage={
            "claude-sonnet-5-6": {
                "inputTokens": 99999,
                "outputTokens": 99999,
                "cacheReadInputTokens": 0,
                "cacheCreationInputTokens": 0,
                "webSearchRequests": 0,
                "costUSD": 1.0,
                "contextWindow": 200000,
                "maxOutputTokens": 64000,
            },
        },
    )


_ECHO = UserMessage(content="Stands for Claude Code's replay of the newest prompt in a scripted stream.")
_FIRST_ECHO = UserMessage(content="Stands for Claude Code's replay of the first prompt in a scripted stream.")


@dataclass
class _ScriptedClaudeSDKClient(_FakeClaudeSDKClient):
    """Fake client whose message stream gets the next script after each prompt."""

    turns: ClassVar[list[list[Message]]] = []

    async def _reply(self) -> list[Message]:
        script = type(self).turns.pop(0)
        return [self._echo() if item is _ECHO else self._echo(0) if item is _FIRST_ECHO else item for item in script]


@dataclass
class _BufferedFakeClaudeSDKClient(_FakeClaudeSDKClient):
    """Fake client that, like the SDK, stops reading Claude Code's output once 100 messages sit unread.

    Claude Code answers a control request after everything it sent before, so the answer then never arrives.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.stream = asyncio.Queue(maxsize=100)
        self.sending: asyncio.Task[None] | None = None

    def send_on_its_own(self, messages: list[Message]) -> None:
        """Have Claude Code send ``messages`` in a turn it starts on its own, such as after a background task."""

        async def send() -> None:
            for message in messages:
                await self.stream.put(message)

        self.sending = asyncio.create_task(send())

    async def set_model(self, model: str | None = None) -> None:
        if self.sending is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self.sending), timeout=1)
            except TimeoutError as error:
                message = "Control request timeout: set_model"
                raise Exception(message) from error  # noqa: TRY002 - the SDK raises a plain Exception
        await super().set_model(model)


@dataclass
class _SlowFakeClaudeSDKClient(_FakeClaudeSDKClient):
    """Slow fake client used to validate session locking behavior."""

    instances: ClassVar[list[_SlowFakeClaudeSDKClient]] = []  # ty: ignore[incompatible-attribute-override]  # own list per fake
    active_queries: ClassVar[int] = 0
    max_concurrent_queries: ClassVar[int] = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        _SlowFakeClaudeSDKClient.instances.append(self)

    async def query(self, prompt: AsyncIterable[dict[str, Any]], session_id: str = "default") -> None:
        type(self).active_queries += 1
        type(self).max_concurrent_queries = max(type(self).max_concurrent_queries, type(self).active_queries)
        await asyncio.sleep(0.03)
        await super().query(prompt, session_id=session_id)
        type(self).active_queries -= 1


@dataclass
class _InterruptibleFakeClaudeSDKClient(_FakeClaudeSDKClient):
    """Fake client whose query blocks until interrupt is called."""

    instances: ClassVar[list[_InterruptibleFakeClaudeSDKClient]] = []  # ty: ignore[incompatible-attribute-override]  # own list per fake
    created_event: ClassVar[asyncio.Event | None] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.query_started = asyncio.Event()
        self._release_query = asyncio.Event()
        _InterruptibleFakeClaudeSDKClient.instances.append(self)
        if _InterruptibleFakeClaudeSDKClient.created_event is not None:
            _InterruptibleFakeClaudeSDKClient.created_event.set()

    async def query(self, prompt: AsyncIterable[dict[str, Any]], session_id: str = "default") -> None:
        await super().query(prompt, session_id=session_id)
        self.query_started.set()
        await self._release_query.wait()

    async def interrupt(self) -> None:
        self.interrupted = True
        self._release_query.set()


@dataclass
class _TimeJumpFakeClaudeSDKClient(_FakeClaudeSDKClient):
    """Fake client that advances a shared monotonic clock while querying."""

    instances: ClassVar[list[_TimeJumpFakeClaudeSDKClient]] = []  # ty: ignore[incompatible-attribute-override]  # own list per fake
    jump_seconds: ClassVar[float] = 0.0
    clock: ClassVar[dict[str, float] | None] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _TimeJumpFakeClaudeSDKClient.instances.append(self)

    async def query(self, prompt: AsyncIterable[dict[str, Any]], session_id: str = "default") -> None:
        await super().query(prompt, session_id=session_id)
        if type(self).clock is not None:
            type(self).clock["now"] += type(self).jump_seconds


@dataclass
class _BlockingPromptFakeClaudeSDKClient(_FakeClaudeSDKClient):
    """Fake client that blocks only for a configured prompt value."""

    blocked_prompt: ClassVar[str] = "hold"
    blocked_query_started: ClassVar[asyncio.Event | None] = None
    release_blocked_query: ClassVar[asyncio.Event | None] = None

    async def query(self, prompt: AsyncIterable[dict[str, Any]], session_id: str = "default") -> None:
        await super().query(prompt, session_id=session_id)
        if self.queries[-1] == type(self).blocked_prompt:
            if type(self).blocked_query_started is not None:
                type(self).blocked_query_started.set()
            if type(self).release_blocked_query is not None:
                await type(self).release_blocked_query.wait()


@dataclass
class _ReaderTaskFakeClaudeSDKClient(_FakeClaudeSDKClient):
    """Fake client that, like the SDK, starts a reader task on connect and stops it on disconnect.

    ``receiver`` is the task that reads its messages.
    """

    instances: ClassVar[list[_ReaderTaskFakeClaudeSDKClient]] = []  # ty: ignore[incompatible-attribute-override]  # own list per fake

    def __post_init__(self) -> None:
        super().__post_init__()
        self.reader: asyncio.Task[None] | None = None
        self.receiver: asyncio.Task[Any] | None = None
        self.connect_task: asyncio.Task[Any] | None = None
        self.disconnect_task: asyncio.Task[Any] | None = None
        _ReaderTaskFakeClaudeSDKClient.instances.append(self)

    async def connect(self) -> None:
        await super().connect()
        self.connect_task = asyncio.current_task()
        self.reader = asyncio.create_task(asyncio.Event().wait())

    async def receive_messages(self) -> AsyncGenerator[Message]:
        self.receiver = asyncio.current_task()
        async for message in super().receive_messages():
            yield message

    async def disconnect(self) -> None:
        self.disconnect_task = asyncio.current_task()
        assert self.reader is not None
        self.reader.cancel()
        await super().disconnect()


@dataclass
class _SlowCleanupFakeClaudeSDKClient(_FakeClaudeSDKClient):
    """Fake client whose connect blocks and, like the SDK, disconnects slowly when that connect is interrupted."""

    instances: ClassVar[list[_SlowCleanupFakeClaudeSDKClient]] = []  # ty: ignore[incompatible-attribute-override]  # own list per fake
    connect_started: ClassVar[asyncio.Event | None] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.disconnect_started = asyncio.Event()
        self.disconnected = False
        _SlowCleanupFakeClaudeSDKClient.instances.append(self)

    async def connect(self) -> None:
        assert type(self).connect_started is not None
        type(self).connect_started.set()
        try:
            await asyncio.Event().wait()
        except BaseException:
            await self.disconnect()
            raise

    async def disconnect(self) -> None:
        self.disconnect_started.set()
        await asyncio.sleep(0.05)
        self.disconnected = True


@dataclass
class _CancelledStartFakeClaudeSDKClient(_FakeClaudeSDKClient):
    """Fake client whose first start is cancelled as its connect succeeds, and whose cleanup then fails or sticks."""

    instances: ClassVar[list[_CancelledStartFakeClaudeSDKClient]] = []  # ty: ignore[incompatible-attribute-override]  # own list per fake
    on_connected: ClassVar[list[Callable[[], object]]] = []
    stuck_cleanup: ClassVar[asyncio.Event | None] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _CancelledStartFakeClaudeSDKClient.instances.append(self)

    async def connect(self) -> None:
        await super().connect()
        if self is type(self).instances[0]:
            for callback in type(self).on_connected:
                callback()

    async def disconnect(self) -> None:
        if self is type(self).instances[0]:
            if type(self).stuck_cleanup is None:
                msg = "disconnect failed"
                raise RuntimeError(msg)
            await type(self).stuck_cleanup.wait()
        await super().disconnect()


@dataclass
class _FailingClaudeSDKClient(_FakeClaudeSDKClient):
    """Fake client whose query fails with a typed SDK error."""

    async def query(self, prompt: AsyncIterable[dict[str, Any]], session_id: str = "default") -> None:
        await super().query(prompt, session_id=session_id)
        message = "boom"
        raise ClaudeSDKError(message)


@dataclass
class _GatewayProbeClaudeSDKClient(_FakeClaudeSDKClient):
    """Gateway probe client that sends Anthropic-compatible requests to a local stub server."""

    instances: ClassVar[list[_GatewayProbeClaudeSDKClient]] = []  # ty: ignore[incompatible-attribute-override]  # own list per fake

    def __post_init__(self) -> None:
        super().__post_init__()
        _GatewayProbeClaudeSDKClient.instances.append(self)

    async def _reply(self) -> list[Message]:
        env = self.options.env or {}
        base_url = env.get("ANTHROPIC_BASE_URL")
        if not base_url:
            message = "ANTHROPIC_BASE_URL is required for gateway probe test client"
            raise ClaudeSDKError(message)

        token = env.get("ANTHROPIC_AUTH_TOKEN") or env.get("ANTHROPIC_API_KEY")
        headers = {
            "authorization": f"Bearer {token}" if token else "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        if "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS" not in env:
            headers["anthropic-beta"] = "tools-2024-04-04"

        body = {
            "model": self.options.model or "claude-sonnet-5",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": self.queries[-1]}],
        }

        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.post(f"{base_url.rstrip('/')}/v1/messages", headers=headers, json=body)

        if response.status_code >= 400:
            message = f"{response.status_code} {response.text}"
            raise ClaudeSDKError(message)

        payload = response.json()
        content = payload.get("content", [])
        text = ""
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = str(block.get("text", ""))
                    break
        return self._answer(text or "gateway-empty")


async def _in_call[T](context: ToolCallContext, call: Awaitable[T]) -> T:
    """Await ``call``, one of a tool method's, inside a tool call of ``context``, as an agent's run calls it."""

    async def entrypoint() -> T:
        return await call

    function = ToolFunction(
        name="claude_probe",
        description=None,
        parameters={"type": "object", "properties": {}, "required": []},
        entrypoint=entrypoint,
    )
    result = await run_tool_call(function, {}, context, middleware=())
    if result.error is not None:
        raise result.error
    return cast("T", result.value)


@pytest.fixture
def fake_manager(monkeypatch: pytest.MonkeyPatch) -> claude_agent_module._ClaudeSessionManager:
    """Use an isolated in-memory manager and fake SDK client for each test."""
    _FakeClaudeSDKClient.instances = []
    manager = claude_agent_module._ClaudeSessionManager()
    monkeypatch.setattr(claude_agent_module.ClaudeAgentTools, "_session_manager", manager)
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _FakeClaudeSDKClient)
    return manager


@pytest.fixture
def fake_anthropic_gateway() -> Iterator[dict[str, Any]]:
    """Start a local fake Anthropic-compatible gateway for integration-style tests."""
    requests: list[dict[str, Any]] = []
    state: dict[str, Any] = {"fail_next": False}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            content_length = int(self.headers.get("content-length", "0"))
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8") or "{}")
            request_info = {
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "payload": payload,
            }
            requests.append(request_info)

            if self.path != "/v1/messages":
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"not_found"}')
                return

            if state["fail_next"]:
                state["fail_next"] = False
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"forced gateway error"}}')
                return

            messages = payload.get("messages", [])
            user_text = ""
            if isinstance(messages, list) and messages:
                first = messages[0]
                if isinstance(first, dict):
                    user_text = str(first.get("content", ""))

            response = {
                "id": f"msg-{len(requests)}",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": f"gateway:{user_text}"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
            encoded = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ANN401
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    address = server.server_address
    host_raw = address[0]
    port = int(address[1])
    host = host_raw.decode("utf-8") if isinstance(host_raw, bytes) else str(host_raw)
    base_url = f"http://{host}:{port}"

    try:
        yield {"base_url": base_url, "requests": requests, "state": state}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


def test_claude_agent_tool_registered_in_metadata() -> None:
    """Claude session tool should be visible in metadata."""
    assert "claude_agent" in builtin_tool_registry()
    metadata = builtin_tool_registry().entries["claude_agent"]
    assert metadata.display_name == "Claude Agent SDK"


@pytest.mark.parametrize(
    ("method_name", "expected_params"),
    [
        ("claude_agent_read", ("session_label",)),
        ("claude_agent_write", ("action", "prompt", "session_label", "resume", "fork_session")),
    ],
)
def test_claude_tool_type_hints_resolve_at_runtime(
    method_name: str,
    expected_params: tuple[str, ...],
) -> None:
    """All tool methods should have resolvable runtime type hints for Agno parser compatibility."""
    method = getattr(claude_agent_module.ClaudeAgentTools, method_name)
    hints = get_type_hints(method, globalns=vars(claude_agent_module))
    for param_name in expected_params:
        assert param_name in hints


_CLAUDE_CALL = ToolCallContext(run_id="synthetic-run", session_id="synthetic-conversation", user_id=None)


def _claude_config(
    paths: RuntimePaths,
    *,
    agent: str = "coder",
    private_per: Literal["user", "user_agent"] | None = None,
    **tool_settings: object,
) -> Config:
    agent_settings: dict[str, object] = {
        "display_name": "Synthetic coder",
        "role": "Test Claude sessions",
        "tools": [{"claude_agent": tool_settings}],
    }
    if private_per is not None:
        agent_settings["private"] = {"per": private_per}
    return validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "synthetic-model"}},
            "defaults": {"tools": []},
            "agents": {agent: agent_settings},
        },
        paths,
    )


def _build_claude(
    root: Path,
    *,
    agent: str = "coder",
    requester: str = "@alice:example.org",
    private_per: Literal["user", "user_agent"] | None = None,
    **tool_settings: object,
) -> claude_agent_module.ClaudeAgentTools:
    paths = _test_runtime_paths(root)
    config = _claude_config(paths, agent=agent, private_per=private_per, **tool_settings)
    registry = builtin_tool_registry()
    toolkit = build_agent_toolkit(
        "claude_agent",
        agent_tools=resolve_agent_tools(config, agent, registry),
        placement=tool_placement(paths, registry),
        runtime_paths=paths,
        execution_identity=ToolExecutionIdentity(
            channel="openai_compat",
            agent_name=agent,
            requester_id=requester,
            room_id=None,
            thread_id=None,
            resolved_thread_id=None,
            session_id=_CLAUDE_CALL.session_id,
        ),
        tool_config_overrides=tool_settings,
    )
    assert isinstance(toolkit, claude_agent_module.ClaudeAgentTools)
    return toolkit


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_manager")
async def test_plugin_composed_claude_shares_the_dispatch_session_with_the_ordinary_tool(tmp_path: Path) -> None:
    """The documented plugin construction works only for the active dispatch's owner."""
    paths = _test_runtime_paths(tmp_path)
    config = _claude_config(paths)
    runtime = make_test_tool_runtime_context(
        agent_name="coder",
        target=MessageTarget.resolve(room_id="!room:example.org", thread_id=None, reply_to_event_id=None),
        requester_id="@alice:example.org",
        client=make_matrix_client_mock(),
        config=config,
        runtime_paths=paths,
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
    )
    registry = runtime.plugins.tools
    ordinary = build_agent_toolkit(
        "claude_agent",
        agent_tools=resolve_agent_tools(config, runtime.agent_name, registry),
        placement=tool_placement(paths, registry),
        runtime_paths=paths,
        execution_identity=runtime.execution_identity,
    )
    assert ordinary is not None
    session_id = runtime.execution_identity.session_id
    assert session_id is not None
    call = replace(_CLAUDE_CALL, session_id=session_id)

    async def plugin(action: str) -> str:
        context = get_tool_runtime_context()
        assert context is not None
        toolkit = get_tool_by_name(
            "claude_agent",
            context.runtime_paths,
            tools=context.plugins.tools,
            runtime_config=context.config,
            worker_target=context.resolve_worker_target(),
        )
        functions = toolkit_functions(toolkit)
        if action == "read":
            return cast("str", await functions["claude_agent_read"]())
        return cast("str", await functions["claude_agent_write"](action=action))

    target = runtime.resolve_worker_target()

    async def start_with_original_target() -> str:
        toolkit = get_tool_by_name("claude_agent", paths, tools=registry, runtime_config=config, worker_target=target)
        return cast("str", await toolkit_functions(toolkit)["claude_agent_write"](action="start"))

    mismatched_runtime = replace(runtime, requester_id="@bob:example.org")
    for dispatch in (None, mismatched_runtime):
        with tool_runtime_context(dispatch):
            assert "require a resolved agent" in await _in_call(call, start_with_original_target())
    assert not _FakeClaudeSDKClient.instances

    with tool_runtime_context(runtime):
        assert "Started" in await _in_call(call, plugin("start"))
        send = toolkit_functions(ordinary)["claude_agent_write"]
        assert "Echo: hello" in await _in_call(call, send(action="send", prompt="hello"))
        assert "is active" in await _in_call(call, plugin("read"))
        assert "Interrupt sent" in await _in_call(call, plugin("interrupt"))
        assert "Closed" in await _in_call(call, plugin("end"))
    [client] = _FakeClaudeSDKClient.instances
    assert client.queries == ["hello"]
    assert client.interrupted
    assert not client.connected


@pytest.mark.asyncio
@pytest.mark.parametrize("private_per", ["user", "user_agent"])
@pytest.mark.usefixtures("fake_manager")
async def test_private_claude_lifecycle_is_requester_owned(
    tmp_path: Path,
    private_per: Literal["user", "user_agent"],
) -> None:
    """The same label in the same conversation does not let two requesters share or control a session."""
    alice = _build_claude(tmp_path, private_per=private_per, continue_conversation=True, max_sessions=1)
    bob = _build_claude(
        tmp_path,
        private_per=private_per,
        requester="@bob:example.org",
        continue_conversation=True,
        max_sessions=1,
    )
    call = partial(_in_call, _CLAUDE_CALL)
    label = "work"
    assert "Started" in await call(alice.claude_agent_write(action="start", session_label=label))
    assert "Echo: alice" in await call(alice.claude_agent_write(action="send", prompt="alice", session_label=label))
    assert "No active" in await call(bob.claude_agent_read(session_label=label))
    for action in ("interrupt", "end"):
        assert "No active" in await call(bob.claude_agent_write(action=action, session_label=label))
    assert "Echo: bob" in await call(bob.claude_agent_write(action="send", prompt="bob", session_label=label))
    alice_again = _build_claude(tmp_path, private_per=private_per, continue_conversation=True, max_sessions=1)
    assert "Echo: again" in await call(
        alice_again.claude_agent_write(action="send", prompt="again", session_label=label),
    )
    first, second = _FakeClaudeSDKClient.instances
    assert first.queries == ["alice", "again"]
    assert second.queries == ["bob"]
    for client in (first, second):
        assert not client.options.continue_conversation
        assert "no-session-persistence" in client.options.extra_args
    status = await call(alice.claude_agent_read(session_label=label))
    assert "is active" in status
    for internal in (str(tmp_path), _CLAUDE_CALL.session_id, "claude-session-123"):
        assert internal not in status
    assert "Interrupt sent" in await call(bob.claude_agent_write(action="interrupt", session_label=label))
    assert second.interrupted
    assert not first.interrupted
    assert "Closed" in await call(bob.claude_agent_write(action="end", session_label=label))
    assert not second.connected
    assert first.connected


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_manager")
async def test_detached_claude_shares_only_within_a_shared_agent_and_storage_root(tmp_path: Path) -> None:
    """Detached calls have no Matrix context but still resolve an agent and storage."""
    call = partial(_in_call, _CLAUDE_CALL)
    for root, agent, requester, prompt in (
        (tmp_path / "first", "coder", "@alice:example.org", "one"),
        (tmp_path / "first", "coder", "@bob:example.org", "two"),
        (tmp_path / "first", "writer", "@alice:example.org", "three"),
        (tmp_path / "second", "coder", "@alice:example.org", "four"),
    ):
        tools = _build_claude(root, agent=agent, requester=requester, continue_conversation=True)
        assert f"Echo: {prompt}" in await call(tools.claude_agent_write(action="send", prompt=prompt))
    assert [client.queries for client in _FakeClaudeSDKClient.instances] == [["one", "two"], ["three"], ["four"]]
    for client in _FakeClaudeSDKClient.instances:
        assert client.options.continue_conversation
        assert "no-session-persistence" not in client.options.extra_args


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_manager")
async def test_private_claude_rejects_disk_continuation_before_opening(tmp_path: Path) -> None:
    """Private calls cannot attach to a persisted Claude session of unverified ownership."""
    tools = _build_claude(tmp_path, private_per="user", continue_conversation=True)
    call = partial(_in_call, _CLAUDE_CALL)
    assert "private agents" in await call(tools.claude_agent_write(action="send", prompt="hello", resume="synthetic"))
    assert "private agents" in await call(tools.claude_agent_write(action="start", fork_session=True))
    assert not _FakeClaudeSDKClient.instances


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("runtime_config", "agent_name", "agent_state_root"),
    [
        pytest.param(None, "coder", _TEST_STATE_ROOT, id="missing-config"),
        pytest.param(_TEST_CONFIG, None, _TEST_STATE_ROOT, id="missing-name"),
        pytest.param(_TEST_CONFIG, "coder", None, id="missing-root"),
        pytest.param(_TEST_CONFIG, "unknown", _TEST_STATE_ROOT, id="unknown-agent"),
    ],
)
@pytest.mark.usefixtures("fake_manager")
async def test_claude_refuses_to_open_a_session_without_a_resolved_owner(
    runtime_config: Config | None,
    agent_name: str | None,
    agent_state_root: Path | None,
) -> None:
    """An incomplete owner cannot fall back to a shared session."""
    tools = claude_agent_module.ClaudeAgentTools(
        agent_name=agent_name,
        agent_state_root=agent_state_root,
        runtime_config=runtime_config,
    )
    assert "require a resolved agent" in await _in_call(_CLAUDE_CALL, tools.claude_agent_write(action="start"))
    assert "require a resolved agent" in await _in_call(_CLAUDE_CALL, tools.claude_agent_read())
    assert not _FakeClaudeSDKClient.instances


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_manager")
async def test_private_claude_setup_errors_do_not_expose_cli_details(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The private CLI can fail with raw details that should stay out of tool results."""

    class _FailedConnect(_FakeClaudeSDKClient):
        async def connect(self) -> None:
            msg = f"Claude could not read {tmp_path}/synthetic-transcript.jsonl"
            raise ClaudeSDKError(msg)

    monkeypatch.setattr(process_module, "ClaudeSDKClient", _FailedConnect)
    tools = _build_claude(tmp_path, private_per="user")
    call = partial(_in_call, _CLAUDE_CALL)
    error = await call(tools.claude_agent_write(action="start"))
    assert "Failed to start Claude session" in error
    assert str(tmp_path) not in error
    assert "No active" in await call(tools.claude_agent_read())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("private", "partial_text", "is_error", "expected"),
    [
        pytest.param(True, "Partial reply.", True, "Claude reported an error: Partial reply.", id="private-partial"),
        pytest.param(True, "", True, "Claude reported an error.", id="private-no-text"),
        pytest.param(False, "", True, "Claude reported an error: Result sentinel.", id="shared-fallback"),
        pytest.param(True, "", False, "Result sentinel.", id="private-success-fallback"),
    ],
)
@pytest.mark.usefixtures("fake_manager")
async def test_claude_turn_result_preserves_text_and_hides_private_error_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    private: bool,
    partial_text: str,
    is_error: bool,
    expected: str,
) -> None:
    """A private error can report assistant text, but not raw details from the final result."""
    messages: list[Message] = [_ECHO]
    if partial_text:
        messages.append(_claude_response("claude-sonnet-5-6", "msg-1", 1, text=partial_text))
    messages.append(replace(_claude_result(1), is_error=is_error, result="Result sentinel.", total_cost_usd=None))
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [messages])
    tools = _build_claude(tmp_path, private_per="user" if private else None)

    assert await _in_call(_CLAUDE_CALL, tools.claude_agent_write(action="send", prompt="hello")) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("private", "partial", "is_error", "expected"),
    [
        pytest.param(True, True, True, "Claude reported an error: Partial reply.", id="private-mixed"),
        pytest.param(True, False, True, "Claude reported an error.", id="private-error"),
        pytest.param(True, False, False, "Claude session completed without text output.", id="private-success-result"),
        pytest.param(False, False, True, "Claude reported an error: Diagnostic sentinel.", id="shared"),
    ],
)
@pytest.mark.usefixtures("fake_manager")
async def test_claude_private_turn_does_not_return_assistant_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    private: bool,
    partial: bool,
    is_error: bool,
    expected: str,
) -> None:
    """Claude Code can emit diagnostic text as a message and repeat it as the final result."""
    diagnostic = "Diagnostic sentinel."
    messages: list[Message] = [_ECHO]
    if partial:
        messages.append(_claude_response("claude-sonnet-5-6", "msg-1", 1, text="Partial reply."))
    messages.append(replace(_claude_response("<synthetic>", "msg-2", 0, text=diagnostic), error="rate_limit"))
    messages.append(replace(_claude_result(1), is_error=is_error, result=diagnostic, total_cost_usd=None))
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [messages])
    tools = _build_claude(tmp_path, private_per="user" if private else None)

    assert await _in_call(_CLAUDE_CALL, tools.claude_agent_write(action="send", prompt="hello")) == expected


@pytest.mark.asyncio
async def test_claude_send_reuses_session(fake_manager: claude_agent_module._ClaudeSessionManager) -> None:  # noqa: ARG001
    """Repeated calls in the same run context should reuse one SDK client session."""
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    first = await _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello"))
    second = await _in_call(run_context, tools.claude_agent_write(action="send", prompt="again"))

    assert "Echo: hello" in first
    assert "Echo: again" in second
    assert len(_FakeClaudeSDKClient.instances) == 1
    assert _FakeClaudeSDKClient.instances[0].queries == ["hello", "again"]


@pytest.mark.asyncio
async def test_claude_send_replaces_session_when_gateway_changes(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
) -> None:
    """A rebuilt toolkit must not send its prompt to the previous gateway's process."""
    cloud = _shared_tools(anthropic_base_url="https://claude.example.com")
    local = _shared_tools(anthropic_base_url="http://localhost:8080")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    await _in_call(run_context, cloud.claude_agent_write(action="send", prompt="cloud"))
    reply = await _in_call(run_context, local.claude_agent_write(action="send", prompt="local"))

    first, second = _FakeClaudeSDKClient.instances
    assert first.connected is False
    assert first.options.env["ANTHROPIC_BASE_URL"] == "https://claude.example.com"
    assert first.queries == ["cloud"]
    assert second.options.env["ANTHROPIC_BASE_URL"] == "http://localhost:8080"
    assert second.queries == ["local"]
    assert "Echo: local" in reply


@pytest.mark.asyncio
async def test_claude_send_sets_gateway_env_vars(fake_manager: claude_agent_module._ClaudeSessionManager) -> None:  # noqa: ARG001
    """Gateway configuration should be propagated to Claude SDK env vars."""
    tools = _shared_tools(
        api_key="sk-test",
        anthropic_base_url="http://litellm.local",
        anthropic_auth_token="gateway-token",  # noqa: S106
        disable_experimental_betas=True,
    )
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    await _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello"))

    options = _FakeClaudeSDKClient.instances[0].options
    assert options.env == {
        "ANTHROPIC_API_KEY": "sk-test",
        "ANTHROPIC_BASE_URL": "http://litellm.local",
        "ANTHROPIC_AUTH_TOKEN": "gateway-token",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    }


@pytest.mark.asyncio
async def test_claude_send_sets_session_control_options(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
) -> None:
    """Runtime session control fields pass through to ClaudeAgentOptions, the resume ID stripped, and prompts echo."""
    tools = _shared_tools(
        api_key="sk-test",
        continue_conversation=True,
    )
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    await _in_call(
        run_context,
        tools.claude_agent_write(
            action="send",
            prompt="hello",
            resume=" session_resume_123 ",
            fork_session=True,
        ),
    )

    options = _FakeClaudeSDKClient.instances[0].options
    assert options.continue_conversation is True
    assert options.resume == "session_resume_123"
    assert options.fork_session is True
    assert options.extra_args == {"replay-user-messages": None}


@pytest.mark.asyncio
async def test_claude_send_uses_agent_model_when_tool_model_unset(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
) -> None:
    """Agent model id should be used when tool-config model is not set."""
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)
    with _as_agent("general", model_id="claude-sonnet-5"):
        await _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello"))

    options = _FakeClaudeSDKClient.instances[0].options
    assert options.model == "claude-sonnet-5"


@pytest.mark.asyncio
async def test_claude_send_switches_a_reused_session_to_each_reply_model(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
) -> None:
    """A reused session runs each turn on that reply's model, such as an over-budget fallback."""
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    for model_id in ["claude-opus-5-6", "claude-haiku-5-5", "claude-haiku-5-5", "claude-opus-5-6"]:
        with _as_agent("general", model_id=model_id):
            await _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello"))

    [client] = _FakeClaudeSDKClient.instances
    assert client.options.model == "claude-opus-5-6"
    assert client.set_models == ["claude-haiku-5-5", "claude-opus-5-6"]
    assert client.query_models == ["claude-opus-5-6", "claude-haiku-5-5", "claude-haiku-5-5", "claude-opus-5-6"]


@pytest.mark.asyncio
async def test_claude_send_reuses_the_session_after_a_configured_model_edit_without_policy(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
) -> None:
    """A configured-model edit does not retire the SDK process unless policy binds it to the model."""
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)
    with _as_agent("general"):
        for model in ("claude-opus-5-6", "claude-haiku-5-5"):
            tools = _shared_tools(api_key="sk-test", model=model)
            await _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello"))

    [client] = _FakeClaudeSDKClient.instances
    assert client.options.model == "claude-opus-5-6"
    assert client.set_models == ["claude-haiku-5-5"]
    assert client.query_models == ["claude-opus-5-6", "claude-haiku-5-5"]


@pytest.mark.asyncio
async def test_claude_send_switches_models_after_claude_code_sends_many_messages_on_its_own(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Messages Claude Code sends while no call reads never stall the session, so a later call can switch models."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _BufferedFakeClaudeSDKClient)
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)
    with _as_agent("general", model_id="claude-opus-5-6"):
        await _in_call(run_context, tools.claude_agent_write(action="send", prompt="Run the tests in the background"))
    [client] = cast("list[_BufferedFakeClaudeSDKClient]", _FakeClaudeSDKClient.instances)
    steps = [_claude_response("claude-opus-5-6", f"msg-{step}", 10, text=f"Step {step}.") for step in range(150)]
    client.send_on_its_own([*steps, _self_started_result(30)])

    with _as_agent("general", model_id="claude-haiku-5-5"):
        reply = await asyncio.wait_for(
            _in_call(run_context, tools.claude_agent_write(action="send", prompt="What now?")),
            timeout=10,
        )

    assert client.set_models == ["claude-haiku-5-5"]
    assert reply.startswith("Step 0.\nStep 1.\n")
    assert "Step 149.\nEcho: What now?\n\n" in reply


@pytest.mark.asyncio
async def test_claude_send_replaces_a_session_whose_control_request_failed(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A control request that fails, such as one Claude Code never answers, closes the session for the next call."""

    class _UnansweredControlClaudeSDKClient(_FakeClaudeSDKClient):
        async def set_model(self, model: str | None = None) -> None:  # noqa: ARG002
            message = "Control request timeout: set_model"
            raise Exception(message)  # noqa: TRY002 - the SDK raises a plain Exception

    monkeypatch.setattr(process_module, "ClaudeSDKClient", _UnansweredControlClaudeSDKClient)
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)
    with _as_agent("general", model_id="claude-opus-5-6"):
        await _in_call(run_context, tools.claude_agent_write(action="send", prompt="Start"))
    with _as_agent("general", model_id="claude-haiku-5-5"):
        failed = await _in_call(run_context, tools.claude_agent_write(action="send", prompt="Next"))
        retried = await _in_call(run_context, tools.claude_agent_write(action="send", prompt="Next"))

    assert "Claude session error: Control request timeout: set_model" in failed
    assert "Echo: Next" in retried
    first, second = _FakeClaudeSDKClient.instances
    assert first.connected is False
    assert second.options.model == "claude-haiku-5-5"


@pytest.mark.asyncio
async def test_claude_send_tool_model_overrides_agent_model(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
) -> None:
    """Explicit tool-config model should override the calling agent model id."""
    tools = _shared_tools(api_key="sk-test", model="claude-opus-5")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)
    with _as_agent("general", model_id="claude-sonnet-5"):
        await _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello"))

    options = _FakeClaudeSDKClient.instances[0].options
    assert options.model == "claude-opus-5"


@pytest.mark.asyncio
async def test_claude_send_with_different_session_labels_creates_multiple_sessions(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
) -> None:
    """Different explicit session labels should map to independent sessions."""
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    await _in_call(run_context, tools.claude_agent_write(action="send", prompt="first", session_label="a"))
    await _in_call(run_context, tools.claude_agent_write(action="send", prompt="second", session_label="b"))

    assert len(_FakeClaudeSDKClient.instances) == 2


@pytest.fixture
def blocking_prompt_client(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001 - installed over the plain fake
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Install the fake whose ``hold`` prompt blocks until released, with fresh events."""
    monkeypatch.setattr(_BlockingPromptFakeClaudeSDKClient, "blocked_query_started", asyncio.Event())
    monkeypatch.setattr(_BlockingPromptFakeClaudeSDKClient, "release_blocked_query", asyncio.Event())
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _BlockingPromptFakeClaudeSDKClient)


@pytest.mark.asyncio
@pytest.mark.usefixtures("blocking_prompt_client")
async def test_idle_sweep_skips_a_session_whose_call_runs_past_its_ttl(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The idle sweep skips a session whose call is still running past its TTL."""
    clock = {"now": 0.0}

    def _fake_monotonic() -> float:
        return clock["now"]

    monkeypatch.setattr(claude_agent_module, "monotonic", _fake_monotonic)
    monkeypatch.setattr(claude_agent_module, "_SWEEP_INTERVAL_SECONDS", 0)

    tools = _shared_tools(api_key="sk-test", session_ttl_minutes=1)
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    first_send = asyncio.create_task(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="hold", session_label="a")),
    )
    try:
        await asyncio.wait_for(_BlockingPromptFakeClaudeSDKClient.blocked_query_started.wait(), timeout=1)

        # Simulate long-running in-flight work that exceeds TTL.
        clock["now"] = 61.0

        # The sweep runs between the steps of this call, which opens another session.
        second_result = await asyncio.wait_for(
            _in_call(run_context, tools.claude_agent_write(action="send", prompt="quick", session_label="b")),
            timeout=1,
        )
        assert "Echo: quick" in second_result
        assert {key.label for key in fake_manager._sessions} == {"a", "b"}
    finally:
        _BlockingPromptFakeClaudeSDKClient.release_blocked_query.set()
        await asyncio.wait_for(first_send, timeout=1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("blocking_prompt_client")
async def test_a_stopped_call_starts_its_sessions_idle_time_when_it_stops(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call stopped after running past the TTL leaves Claude Code working, so the sweep counts idle time from then."""
    clock = {"now": 0.0}
    monkeypatch.setattr(claude_agent_module, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(claude_agent_module, "_SWEEP_INTERVAL_SECONDS", 0)
    tools = _shared_tools(api_key="sk-test", session_ttl_minutes=1)
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    stopped = asyncio.create_task(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="hold", session_label="long")),
    )
    try:
        await asyncio.wait_for(_BlockingPromptFakeClaudeSDKClient.blocked_query_started.wait(), timeout=5)
        clock["now"] = 61.0
        stopped.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopped
    finally:
        _BlockingPromptFakeClaudeSDKClient.release_blocked_query.set()

    # Once the sweep has closed another session idle past its TTL, it has also seen the stopped call's session.
    await _in_call(run_context, tools.claude_agent_write(action="send", prompt="quick", session_label="probe"))
    probe = next(session for key, session in fake_manager._sessions.items() if key.label == "probe")
    probe.last_used_at -= probe.ttl_seconds + 1
    await _until(lambda: probe.key not in fake_manager._sessions)
    assert {key.label for key in fake_manager._sessions} == {"long"}


@pytest.mark.asyncio
async def test_claude_send_same_session_is_serialized_by_lock(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent sends to the same session key should serialize query execution."""
    _SlowFakeClaudeSDKClient.instances = []
    _SlowFakeClaudeSDKClient.active_queries = 0
    _SlowFakeClaudeSDKClient.max_concurrent_queries = 0
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _SlowFakeClaudeSDKClient)

    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    first, second = await asyncio.wait_for(
        asyncio.gather(
            _in_call(run_context, tools.claude_agent_write(action="send", prompt="one")),
            _in_call(run_context, tools.claude_agent_write(action="send", prompt="two")),
        ),
        timeout=3,
    )

    assert "Echo: one" in first or "Echo: one" in second
    assert "Echo: two" in first or "Echo: two" in second
    assert len(_SlowFakeClaudeSDKClient.instances) == 1
    assert _SlowFakeClaudeSDKClient.max_concurrent_queries == 1


@pytest.mark.asyncio
async def test_claude_interrupt_does_not_block_while_send_is_running(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupt should be able to cancel an in-flight query for the same session."""
    _InterruptibleFakeClaudeSDKClient.instances = []
    _InterruptibleFakeClaudeSDKClient.created_event = asyncio.Event()
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _InterruptibleFakeClaudeSDKClient)

    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    send_task = asyncio.create_task(_in_call(run_context, tools.claude_agent_write(action="send", prompt="blocking")))
    try:
        await asyncio.wait_for(_InterruptibleFakeClaudeSDKClient.created_event.wait(), timeout=1)
        client = _InterruptibleFakeClaudeSDKClient.instances[0]
        await asyncio.wait_for(client.query_started.wait(), timeout=1)

        interrupt_result = await asyncio.wait_for(
            _in_call(run_context, tools.claude_agent_write(action="interrupt")),
            timeout=1,
        )
        send_result = await asyncio.wait_for(send_task, timeout=1)
    finally:
        if _InterruptibleFakeClaudeSDKClient.instances:
            _InterruptibleFakeClaudeSDKClient.instances[0]._release_query.set()
        if not send_task.done():
            send_task.cancel()
            with suppress(asyncio.CancelledError):
                await send_task

    assert "Interrupt sent" in interrupt_result
    assert "Echo: blocking" in send_result
    assert _InterruptibleFakeClaudeSDKClient.instances[0].interrupted is True


@pytest.mark.asyncio
async def test_claude_send_refreshes_last_used_after_long_query(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long-running turns should not be treated as idle time for TTL expiry."""
    clock = {"now": 0.0}

    def _fake_monotonic() -> float:
        return clock["now"]

    _TimeJumpFakeClaudeSDKClient.instances = []
    _TimeJumpFakeClaudeSDKClient.jump_seconds = 0.0
    _TimeJumpFakeClaudeSDKClient.clock = clock
    monkeypatch.setattr(claude_agent_module, "monotonic", _fake_monotonic)
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _TimeJumpFakeClaudeSDKClient)
    monkeypatch.setattr(claude_agent_module, "_SWEEP_INTERVAL_SECONDS", 0)

    tools = _shared_tools(api_key="sk-test", session_ttl_minutes=1)
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    await _in_call(run_context, tools.claude_agent_write(action="send", prompt="short"))

    _TimeJumpFakeClaudeSDKClient.jump_seconds = 70.0
    await _in_call(run_context, tools.claude_agent_write(action="send", prompt="long"))

    _TimeJumpFakeClaudeSDKClient.jump_seconds = 0.0
    # The sweep runs a pass before the next call reuses the session.
    await asyncio.sleep(0)
    result = await _in_call(run_context, tools.claude_agent_write(action="send", prompt="after-long"))

    assert "Echo: after-long" in result
    assert len(_TimeJumpFakeClaudeSDKClient.instances) == 1
    assert _TimeJumpFakeClaudeSDKClient.instances[0].queries == ["short", "long", "after-long"]


@pytest.mark.asyncio
async def test_session_status_interrupt_and_end(fake_manager: claude_agent_module._ClaudeSessionManager) -> None:  # noqa: ARG001
    """Status/interrupt/end management tools should operate on active sessions."""
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    await _in_call(run_context, tools.claude_agent_write(action="send", prompt="status check"))
    status = await _in_call(run_context, tools.claude_agent_read())
    interrupt = await _in_call(run_context, tools.claude_agent_write(action="interrupt"))
    end = await _in_call(run_context, tools.claude_agent_write(action="end"))

    assert "claude_session_id: claude-session-123" in status
    assert "Interrupt sent" in interrupt
    assert _FakeClaudeSDKClient.instances[0].interrupted is True
    assert "Closed Claude session" in end


_TURN_OWNER: contextvars.ContextVar[object | None] = contextvars.ContextVar("test_claude_turn_owner", default=None)


@pytest.mark.asyncio
async def test_session_opened_during_a_turn_does_not_inherit_the_turn_context(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session outlives its turn, whose contextvars hold the turn's Agent and tools."""
    _ReaderTaskFakeClaudeSDKClient.instances = []
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ReaderTaskFakeClaudeSDKClient)
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    token = _TURN_OWNER.set(object())
    try:
        await _in_call(run_context, tools.claude_agent_write(action="start"))
    finally:
        _TURN_OWNER.reset(token)

    client = _ReaderTaskFakeClaudeSDKClient.instances[0]
    assert client.reader is not None
    assert client.receiver is not None
    assert _TURN_OWNER not in client.reader.get_context()
    assert _TURN_OWNER not in client.receiver.get_context()
    assert fake_manager._sweep is not None
    assert _TURN_OWNER not in fake_manager._sweep.get_context()

    # A later turn ends the session; the task that connected the client still disconnects it.
    await asyncio.create_task(_in_call(run_context, tools.claude_agent_write(action="end")))
    assert client.disconnect_task is client.connect_task
    assert client.reader.cancelled()
    assert client.receiver.cancelled()


@pytest.mark.asyncio
async def test_cancelled_session_start_waits_for_the_sdk_cleanup(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled start-up returns only after the SDK disconnects, even when cancelled again meanwhile."""
    _SlowCleanupFakeClaudeSDKClient.instances = []
    _SlowCleanupFakeClaudeSDKClient.connect_started = asyncio.Event()
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _SlowCleanupFakeClaudeSDKClient)
    tools = _shared_tools(api_key="sk-test")
    start = asyncio.create_task(
        _in_call(
            ToolCallContext(run_id="run-1", session_id="session-1", user_id=None),
            tools.claude_agent_write(action="start"),
        ),
    )
    await _SlowCleanupFakeClaudeSDKClient.connect_started.wait()
    client = _SlowCleanupFakeClaudeSDKClient.instances[0]

    start.cancel()
    await client.disconnect_started.wait()
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start

    assert client.disconnected is True


@pytest.fixture
def cancelled_start_client(monkeypatch: pytest.MonkeyPatch) -> type[_CancelledStartFakeClaudeSDKClient]:
    """Install the cancelled-start fake with fresh class state."""
    monkeypatch.setattr(_CancelledStartFakeClaudeSDKClient, "instances", [])
    monkeypatch.setattr(_CancelledStartFakeClaudeSDKClient, "on_connected", [])
    monkeypatch.setattr(_CancelledStartFakeClaudeSDKClient, "stuck_cleanup", None)
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _CancelledStartFakeClaudeSDKClient)
    return _CancelledStartFakeClaudeSDKClient


@pytest.mark.asyncio
async def test_cancelled_start_stays_cancelled_when_its_cleanup_fails(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    cancelled_start_client: type[_CancelledStartFakeClaudeSDKClient],
) -> None:
    """A disconnect that raises while draining a cancelled start must not replace the cancellation."""
    tools = _shared_tools(api_key="sk-test")
    start = asyncio.create_task(
        _in_call(
            ToolCallContext(run_id="run-1", session_id="session-1", user_id=None),
            tools.claude_agent_write(action="start"),
        ),
    )
    cancelled_start_client.on_connected.append(start.cancel)

    with pytest.raises(asyncio.CancelledError):
        await start


@pytest.mark.asyncio
async def test_stuck_cleanup_of_a_cancelled_start_does_not_block_other_sessions(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    cancelled_start_client: type[_CancelledStartFakeClaudeSDKClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disconnect that never finishes holds a cancelled start, and the manager lock, only until the deadline."""
    monkeypatch.setattr(claude_sdk_process, "_START_CLEANUP_TIMEOUT_SECONDS", 0.05)
    stuck_cleanup = asyncio.Event()
    cancelled_start_client.stuck_cleanup = stuck_cleanup
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)
    start = asyncio.create_task(_in_call(run_context, tools.claude_agent_write(action="start", session_label="first")))
    cancelled_start_client.on_connected.append(start.cancel)

    try:
        done, _pending = await asyncio.wait({start}, timeout=1)
        assert start in done
        assert start.cancelled()
        second = await asyncio.wait_for(
            _in_call(run_context, tools.claude_agent_write(action="start", session_label="second")),
            timeout=1,
        )
        assert second.startswith("Started")
    finally:
        stuck_cleanup.set()
        await asyncio.gather(start, return_exceptions=True)


@pytest.mark.asyncio
async def test_idle_session_closes_on_its_own_after_its_ttl(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each session idle past its TTL closes with no later call, and the next call starts a new one."""
    monkeypatch.setattr(claude_agent_module, "_SWEEP_INTERVAL_SECONDS", 0)
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    for prompt in ["hello", "again"]:
        assert f"Echo: {prompt}" in await _in_call(run_context, tools.claude_agent_write(action="send", prompt=prompt))
        [session] = fake_manager._sessions.values()
        session.last_used_at -= session.ttl_seconds + 1

        # The sweep ends once it closed the last session, and the next session starts another.
        assert fake_manager._sweep is not None
        await fake_manager._sweep
        assert not cast("_FakeClaudeSDKClient", session.process.client).connected
        assert fake_manager._sessions == {}
    assert len(_FakeClaudeSDKClient.instances) == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_manager")
async def test_shared_claude_sessions_and_capacity_use_exact_agent_names(tmp_path: Path) -> None:
    """Even when state paths normalize to the same name, agents reuse and evict only their own sessions."""
    coder = _build_claude(tmp_path, agent="coder", max_sessions=1)
    other = _build_claude(tmp_path, agent="coder_", max_sessions=1)
    call = partial(_in_call, _CLAUDE_CALL)
    for tools, prompt in ((coder, "one"), (other, "two"), (coder, "three"), (other, "four")):
        reply = await call(tools.claude_agent_write(action="send", prompt=prompt, session_label="work"))
        assert f"Echo: {prompt}" in reply
    first, second = _FakeClaudeSDKClient.instances
    assert first.queries == ["one", "three"]
    assert second.queries == ["two", "four"]

    assert "Started" in await call(coder.claude_agent_write(action="start", session_label="replacement"))
    assert "No active" in await call(coder.claude_agent_read(session_label="work"))
    assert "is active" in await call(coder.claude_agent_read(session_label="replacement"))
    assert "is active" in await call(other.claude_agent_read(session_label="work"))
    assert not first.connected
    assert second.connected


@pytest.mark.asyncio
async def test_gateway_probe_posts_to_v1_messages_and_reuses_sdk_session(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    fake_anthropic_gateway: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gateway-mode tool calls should hit /v1/messages with expected auth/version headers."""
    _GatewayProbeClaudeSDKClient.instances = []
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _GatewayProbeClaudeSDKClient)

    tools = _shared_tools(
        api_key="sk-test",
        anthropic_base_url=fake_anthropic_gateway["base_url"],
        anthropic_auth_token="gateway-token",  # noqa: S106
        model="claude-opus-5",
        disable_experimental_betas=True,
    )
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    first = await _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello"))
    second = await _in_call(run_context, tools.claude_agent_write(action="send", prompt="again"))

    assert "gateway:hello" in first
    assert "gateway:again" in second
    assert len(_GatewayProbeClaudeSDKClient.instances) == 1

    requests = fake_anthropic_gateway["requests"]
    assert len(requests) == 2
    for req in requests:
        assert req["path"] == "/v1/messages"
        assert req["headers"]["authorization"] == "Bearer gateway-token"
        assert req["headers"]["anthropic-version"] == "2023-06-01"
        assert "anthropic-beta" not in req["headers"]


@pytest.mark.asyncio
async def test_gateway_probe_can_include_anthropic_beta_header_when_not_disabled(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    fake_anthropic_gateway: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When experimental betas are enabled, the Anthropic beta header should be present."""
    _GatewayProbeClaudeSDKClient.instances = []
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _GatewayProbeClaudeSDKClient)

    tools = _shared_tools(
        api_key="sk-test",
        anthropic_base_url=fake_anthropic_gateway["base_url"],
        anthropic_auth_token="gateway-token",  # noqa: S106
        model="claude-opus-5",
        disable_experimental_betas=False,
    )
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    result = await _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello"))

    assert "gateway:hello" in result
    assert fake_anthropic_gateway["requests"][-1]["headers"]["anthropic-beta"] == "tools-2024-04-04"


@pytest.mark.asyncio
async def test_gateway_probe_error_is_propagated_and_session_is_closed(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    fake_anthropic_gateway: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gateway failures should surface as Claude session errors and tear down the bad session."""
    _GatewayProbeClaudeSDKClient.instances = []
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _GatewayProbeClaudeSDKClient)

    tools = _shared_tools(
        api_key="sk-test",
        anthropic_base_url=fake_anthropic_gateway["base_url"],
        anthropic_auth_token="gateway-token",  # noqa: S106
        model="claude-opus-5",
        disable_experimental_betas=True,
    )
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    fake_anthropic_gateway["state"]["fail_next"] = True
    result = await _in_call(run_context, tools.claude_agent_write(action="send", prompt="boom"))

    assert "Claude session error:" in result
    assert "500" in result
    assert not fake_manager._sessions


@pytest.mark.asyncio
async def test_claude_send_error_does_not_deadlock(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Errors while querying should close the session without hanging on locks."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _FailingClaudeSDKClient)
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    result = await asyncio.wait_for(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello")),
        timeout=1,
    )

    assert "Claude session error: boom" in result
    assert "Session context:" in result
    assert "- continue_conversation: False" in result
    assert "- resume: (none)" in result
    assert not fake_manager._sessions


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exit_error", "reported"),
    [
        pytest.param(
            ProcessError("Command failed", exit_code=-9),
            "Command failed (exit code: -9)",
            id="with-an-error",
        ),
        pytest.param(None, "Claude Code stopped sending messages.", id="without-an-error"),
    ],
)
async def test_claude_cli_exit_while_reading_response_closes_session(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
    exit_error: ProcessError | None,
    reported: str,
) -> None:
    """A CLI that exits mid-turn ends the call with a session error, which closes the session."""

    class _ExitingClaudeSDKClient(_FakeClaudeSDKClient):
        async def receive_messages(self) -> AsyncGenerator[Message]:
            await self.stream.get()
            yield AssistantMessage(content=[TextBlock(text="partial")], model="claude-sonnet")
            if exit_error is not None:
                raise exit_error

    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ExitingClaudeSDKClient)
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    result = await asyncio.wait_for(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello")),
        timeout=1,
    )

    assert f"Claude session error: {reported}" in result
    assert "Session context:" in result
    assert not fake_manager._sessions


@pytest.mark.asyncio
async def test_claude_send_error_includes_runtime_session_hints(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Error output should include runtime session hints for LLM self-correction."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _FailingClaudeSDKClient)
    tools = _shared_tools(
        api_key="sk-test",
        continue_conversation=True,
        cwd="/workspace/demo-cwd",
    )
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    result = await asyncio.wait_for(
        _in_call(
            run_context,
            tools.claude_agent_write(
                action="send",
                prompt="hello",
                resume=" resume-xyz ",
                fork_session=True,
            ),
        ),
        timeout=1,
    )

    assert "Claude session error: boom" in result
    assert "Session context:" in result
    assert "- continue_conversation: True" in result
    assert "- resume: requested" in result
    assert "- fork_session: True" in result
    assert "/workspace/demo-cwd" not in result
    assert "note: `resume` must exist" in result
    assert not fake_manager._sessions


@pytest.mark.asyncio
async def test_claude_start_session_error_includes_context(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Start-session failures should return context-rich diagnostics."""

    class _FailingConnectClaudeSDKClient(_FakeClaudeSDKClient):
        async def connect(self) -> None:
            message = "connect failed"
            raise RuntimeError(message)

    monkeypatch.setattr(process_module, "ClaudeSDKClient", _FailingConnectClaudeSDKClient)
    tools = _shared_tools(
        api_key="sk-test",
        continue_conversation=True,
        cwd="/workspace/demo-cwd",
    )
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    result = await _in_call(
        run_context,
        tools.claude_agent_write(
            action="start",
            resume="resume-xyz",
            fork_session=False,
        ),
    )

    assert "Failed to start Claude session: connect failed" in result
    assert "Session context:" in result
    assert "- continue_conversation: True" in result
    assert "- resume: requested" in result
    assert "- fork_session: False" in result


@pytest.mark.asyncio
async def test_a_call_waiting_on_a_session_whose_message_stream_broke_still_returns(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once a session's message stream breaks, every call that reads it gets the error, also one already waiting."""

    class _BrokenStreamClaudeSDKClient(_FakeClaudeSDKClient):
        async def receive_messages(self) -> AsyncGenerator[Message]:
            yield await self.stream.get()
            line = "{not json"
            raise CLIJSONDecodeError(line, ValueError(line))

    monkeypatch.setattr(process_module, "ClaudeSDKClient", _BrokenStreamClaudeSDKClient)
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    replies = await asyncio.wait_for(
        asyncio.gather(
            _in_call(run_context, tools.claude_agent_write(action="send", prompt="one")),
            _in_call(run_context, tools.claude_agent_write(action="send", prompt="two")),
        ),
        timeout=1,
    )

    assert all("Claude session error: Failed to decode JSON: {not json..." in reply for reply in replies)
    assert not fake_manager._sessions


@pytest.mark.asyncio
async def test_a_failed_call_closes_only_the_session_it_used(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that fails after a newer session took its label leaves that newer session open."""
    release_two = asyncio.Event()

    class _BrokenFirstStreamClaudeSDKClient(_FakeClaudeSDKClient):
        async def query(self, prompt: AsyncIterable[dict[str, Any]], session_id: str = "default") -> None:
            await super().query(prompt, session_id=session_id)
            if self.queries[-1] == "two":
                await release_two.wait()

        async def receive_messages(self) -> AsyncGenerator[Message]:
            if self is not _FakeClaudeSDKClient.instances[0]:
                async for message in super().receive_messages():
                    yield message
            yield await self.stream.get()
            line = "{not json"
            raise CLIJSONDecodeError(line, ValueError(line))

    monkeypatch.setattr(process_module, "ClaudeSDKClient", _BrokenFirstStreamClaudeSDKClient)
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    one = asyncio.create_task(_in_call(run_context, tools.claude_agent_write(action="send", prompt="one")))
    two = asyncio.create_task(_in_call(run_context, tools.claude_agent_write(action="send", prompt="two")))
    # "one" fails and removes the first session, while "two" holds that session waiting to send its prompt.
    instances = _FakeClaudeSDKClient.instances
    await _until(lambda: bool(instances) and len(instances[0].queries) == 2 and not fake_manager._sessions)
    three = await asyncio.wait_for(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="three")),
        timeout=1,
    )
    release_two.set()
    failed = await asyncio.wait_for(asyncio.gather(one, two), timeout=1)

    _first, newer = instances
    assert all("Claude session error: Failed to decode JSON" in reply for reply in failed)
    assert "Echo: three" in three
    assert [session.process.client for session in fake_manager._sessions.values()] == [newer]
    assert newer.connected


async def _until(condition: Callable[[], bool]) -> None:
    """Let other tasks run until ``condition`` holds, failing after 10 seconds."""
    # A pytest-timeout raised inside another spinning task, such as the idle sweep, would leave this loop running.
    async with asyncio.timeout(10):
        while not condition():  # noqa: ASYNC110 - the queues polled here signal no event to await
            await asyncio.sleep(0)


async def _stop_when_waiting(call: Coroutine[Any, Any, str]) -> None:
    """Run ``call`` until it sent its prompt and read all Claude Code sent, then stop it as a stopped reply does."""
    [session] = claude_agent_module.ClaudeAgentTools._session_manager._sessions.values()
    client = cast("_FakeClaudeSDKClient", session.process.client)
    prompts = len(client.queries) + 1
    stopped = asyncio.create_task(call)
    await _until(lambda: len(client.queries) == prompts and client.stream.empty() and session.process.messages.empty())
    stopped.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopped


async def _send_metered_turns(
    tmp_path: Path,
    requesters: list[str],
    *,
    api_requests: bool = False,
    model: str | None = None,
    stop_last: bool = False,
    after: Callable[[], Awaitable[object]] | None = None,
) -> tuple[list[str], list[tuple[str | None, str, int, int, int, int]]]:
    """Send one prompt per requester on one session; return the replies and each requester's usage by model.

    With ``stop_last``, the last call is stopped, as a stopped reply stops it, once it waits for more of the stream.
    ``after`` runs once the calls are done, outside every conversation, before the usage is read.
    """
    config, paths, _storage, scope, context = _forced_compaction_context(tmp_path, session=_session("session"))
    load_scope = partial(
        load_scope_session,
        scope=scope,
        session_id="session",
        config=config,
        runtime_paths=paths,
        execution_identity=context.execution_identity,
    )
    tools = _shared_tools(api_key="sk-test", model=model)
    replies: list[str] = []
    for index, requester in enumerate(requesters, start=1):
        # An OpenAI-compatible request has no Matrix conversation, only its authenticated requester.
        requester_context = (
            detached_requester_context(
                DetachedRequesterContext(
                    requester_id=requester,
                    config=config,
                    runtime_paths=paths,
                    agent_reply_memberships=AgentReplyMembershipIndex(),
                    config_provider=lambda: config,
                    budget_monitor=None,
                ),
            )
            if api_requests
            else tool_runtime_context(replace(context, requester_id=requester))
        )
        with helper_usage_context(load_scope()), requester_context:
            call = _in_call(
                ToolCallContext(run_id="run-1", session_id="session", user_id=None),
                tools.claude_agent_write(action="send", prompt="Fix"),
            )
            if not (stop_last and index == len(requesters)):
                replies.append(await call)
                continue
            await _stop_when_waiting(call)
    if after is not None:
        await after()
    report = collect_admin_usage(config=config, runtime_paths=paths)
    return replies, sorted(
        (
            user.user_id,
            model.model,
            model.totals.input_tokens,
            model.totals.output_tokens,
            model.totals.cache_read_tokens,
            model.totals.cache_write_tokens,
        )
        for user in report.user_breakdown
        for model in user.model_breakdown
    )


@pytest.mark.asyncio
async def test_claude_turn_usage_counts_toward_the_conversation_and_requester(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each response of a turn's main conversation counts once, toward the requester who sent the prompt."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    turn = [
        _ECHO,
        _claude_response("claude-sonnet-5-6", "msg-1", 1000, cache_reads=5000, cache_writes=300),
        # Parallel tool uses split one response into messages that share its id and usage.
        _claude_response("claude-sonnet-5-6", "msg-1", 1000, cache_reads=5000, cache_writes=300, text="Testing"),
        # A subagent's messages carry the tool use that started it.
        _claude_response("claude-haiku-5-5", "msg-sub", 700, parent_tool_use_id="tool-1", text="Searched"),
        _claude_response("claude-sonnet-5-6", "msg-2", 100, cache_reads=6000),
        _claude_result(200),
    ]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [turn])

    _replies, rows = await _send_metered_turns(tmp_path, ["@user:localhost"])

    assert rows == [("@user:localhost", "claude-sonnet-5-6", 1100, 200, 11000, 300)]


@pytest.mark.asyncio
async def test_each_claude_turn_counts_only_its_own_usage(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude Code's running totals cover the whole session, so each turn records only its own usage."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    turns = [
        [_ECHO, _claude_response("claude-sonnet-5-6", "msg-1", 1000), _claude_result(200)],
        [_ECHO, _claude_response("claude-sonnet-5-6", "msg-2", 500), _claude_result(60)],
    ]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", turns)

    _replies, rows = await _send_metered_turns(tmp_path, ["@alice:localhost", "@bob:localhost"])

    assert rows == [
        ("@alice:localhost", "claude-sonnet-5-6", 1000, 200, 0, 0),
        ("@bob:localhost", "claude-sonnet-5-6", 500, 60, 0, 0),
    ]


# Claude Code reads a finished background task's output, which arrives as a tool result.
_TASK_OUTPUT = UserMessage(content=[ToolResultBlock(tool_use_id="tool-1", content="3 passed")])
_BACKGROUND_NOTE = _claude_response("claude-sonnet-5-6", "msg-2", 300, text="The background tests passed.")
_SUMMARY = _claude_response("claude-sonnet-5-6", "msg-3", 500, text="Here is the summary.")


def _self_started_result(output_tokens: int) -> ResultMessage:
    """Return the result of a turn Claude Code started on its own, such as a finished background task's notification."""
    return replace(_claude_result(output_tokens), origin={"kind": "task-notification"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second_read",
    [
        pytest.param(
            [_TASK_OUTPUT, _BACKGROUND_NOTE, _self_started_result(30), _ECHO, _SUMMARY, _claude_result(60)],
            id="own-turn",
        ),
        pytest.param([_BACKGROUND_NOTE, _ECHO, _SUMMARY, _self_started_result(90)], id="joins-running-turn"),
    ],
)
async def test_claude_send_answers_its_own_prompt_after_claude_code_starts_a_turn(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    second_read: list[Message],
) -> None:
    """A turn Claude Code starts on its own stays in the next reply, which ends with the turn that used its prompt."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    first_read = [
        _ECHO,
        _claude_response("claude-sonnet-5-6", "msg-1", 1000, text="Started the tests."),
        _claude_result(200),
    ]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [first_read, second_read])

    replies, rows = await asyncio.wait_for(
        _send_metered_turns(tmp_path, ["@alice:localhost", "@bob:localhost"]),
        timeout=10,
    )

    assert replies[0].startswith("Started the tests.\n\n")
    assert replies[1].startswith("The background tests passed.\nHere is the summary.\n\n")
    assert rows == [
        ("@alice:localhost", "claude-sonnet-5-6", 1000, 200, 0, 0),
        ("@bob:localhost", "claude-sonnet-5-6", 800, 90, 0, 0),
    ]


# A command headless Claude Code does not offer, such as /status, gets a result but no echo and runs no turn.
_NO_TURN = replace(_claude_result(0), result="/status isn't available in this environment.")
_BLOCK_REASON = "UserPromptSubmit operation blocked by hook:\ndeploys need approval\n\nOriginal prompt: Deploy it"
_HOOK_BLOCK = SystemMessage(
    subtype="informational",
    data={"type": "system", "subtype": "informational", "content": _BLOCK_REASON, "prevent_continuation": True},
)


@pytest.mark.asyncio
async def test_claude_send_returns_the_result_of_a_prompt_that_runs_no_turn(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prompt that runs no turn gets a result but no echo, and its result follows what Claude reported on its own."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [[_BACKGROUND_NOTE, _self_started_result(30), _NO_TURN]])
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    reply = await asyncio.wait_for(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="/status")),
        timeout=10,
    )

    assert reply.startswith("The background tests passed.\n/status isn't available in this environment.\n\n")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocked_read", "blocked_reply"),
    [
        pytest.param(
            [_HOOK_BLOCK, replace(_claude_result(0), result=_BLOCK_REASON)],
            _BLOCK_REASON,
            id="while-idle",
        ),
        pytest.param(
            # Claude Code drops a prompt a hook blocks while its own turn runs, and that turn goes on.
            [_TASK_OUTPUT, _HOOK_BLOCK, _BACKGROUND_NOTE, _self_started_result(30)],
            f"{_BLOCK_REASON}\nThe background tests passed.",
            id="while-claude-code-runs-its-own-turn",
        ),
    ],
)
async def test_claude_send_returns_why_a_hook_blocked_its_prompt(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    blocked_read: list[Message],
    blocked_reply: str,
) -> None:
    """A prompt a hook blocks gets no echo; the block reason answers it, and the next prompt gets its own reply."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    next_read = [_ECHO, _claude_response("claude-sonnet-5-6", "msg-3", 500, text="Next."), _claude_result(60)]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [blocked_read, next_read])
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    blocked = await asyncio.wait_for(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="Deploy it")),
        timeout=10,
    )
    following = await asyncio.wait_for(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="Next step")),
        timeout=10,
    )

    assert blocked.startswith(f"{blocked_reply}\n\n")
    assert following.startswith("Next.\n\n")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("read", "reply"),
    [
        pytest.param(
            [
                _TASK_OUTPUT,
                SystemMessage(subtype="informational", data={"subtype": "informational", "prevent_continuation": True}),
                _BACKGROUND_NOTE,
                _self_started_result(30),
            ],
            "The background tests passed.",
            id="drop-notice-without-text",
        ),
        pytest.param(
            [
                _claude_response("claude-sonnet-5-6", "msg-1", 500, text="Done."),
                replace(_claude_result(60), origin={"producer": "session-task"}),
            ],
            "Done.",
            id="origin-without-kind",
        ),
    ],
)
async def test_claude_send_reads_claude_code_messages_that_leave_fields_out(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    read: list[Message],
    reply: str,
) -> None:
    """A drop notice without a reason ends the read without text, and an origin without a kind counts as none."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [read])
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    result = await asyncio.wait_for(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="Deploy it")),
        timeout=10,
    )

    assert result.startswith(f"{reply}\n\n")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turns", "second_reply"),
    [
        pytest.param(
            # Accepted limit: the stopped prompt's answer is the next result Claude Code did not start itself.
            [
                [_ECHO],
                [
                    _claude_response("claude-sonnet-5-6", "msg-1", 1000, text="First."),
                    _claude_result(200),
                    _ECHO,
                    _claude_response("claude-sonnet-5-6", "msg-2", 500, text="Second."),
                    _claude_result(60),
                ],
            ],
            "First.",
            id="answer-unread-stays-one-turn-late",
        ),
        pytest.param(
            # Claude Code was running a turn of its own, which the stopped prompt joined after the stop.
            [[], [_FIRST_ECHO, _self_started_result(30), _ECHO, _SUMMARY, _claude_result(60)]],
            "Here is the summary.",
            id="prompt-joined-a-self-started-turn",
        ),
        pytest.param(
            # Claude Code reports the hook's block before the stopped prompt's echo in the turn both reach.
            [[], [_HOOK_BLOCK, _FIRST_ECHO, _BACKGROUND_NOTE, _self_started_result(30)]],
            f"{_BLOCK_REASON}\nThe background tests passed.",
            id="then-a-hook-blocks-the-next-prompt",
        ),
    ],
)
async def test_claude_send_after_a_stopped_call_returns(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    turns: list[list[Message]],
    second_reply: str,
) -> None:
    """A call stopped before Claude answered never leaves the next call waiting."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", turns)
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    await _in_call(run_context, tools.claude_agent_write(action="start"))
    await _stop_when_waiting(_in_call(run_context, tools.claude_agent_write(action="send", prompt="first")))
    second = await asyncio.wait_for(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="Deploy it")),
        timeout=10,
    )

    assert second.startswith(f"{second_reply}\n\n")


@pytest.mark.asyncio
async def test_claude_turns_read_by_a_stopped_call_still_count(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call stopped while it waits for its own answer still counts the turns it already read."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    turns = [
        [_ECHO, _claude_response("claude-sonnet-5-6", "msg-1", 1000), _claude_result(200)],
        [_BACKGROUND_NOTE, _self_started_result(30)],
    ]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", turns)

    _replies, rows = await _send_metered_turns(tmp_path, ["@alice:localhost", "@bob:localhost"], stop_last=True)

    assert rows == [
        ("@alice:localhost", "claude-sonnet-5-6", 1000, 200, 0, 0),
        ("@bob:localhost", "claude-sonnet-5-6", 300, 30, 0, 0),
    ]


async def _expire(
    manager: claude_agent_module._ClaudeSessionManager,
    session_key: claude_agent_module._SessionKey,
) -> None:
    session = manager._sessions[session_key]
    session.last_used_at -= session.ttl_seconds + 1


async def _evict(
    manager: claude_agent_module._ClaudeSessionManager,
    session_key: claude_agent_module._SessionKey,
) -> None:
    await manager.get_or_create(
        replace(session_key, conversation_id="other-conversation"),
        ClaudeAgentOptions(),
        fingerprint="",
        ttl_seconds=3600,
        max_sessions=1,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("close", "stopped"),
    [
        pytest.param(claude_agent_module._ClaudeSessionManager.close, False, id="end-session"),
        pytest.param(
            claude_agent_module._ClaudeSessionManager.close,
            True,
            id="end-session-stopped-while-disconnecting",
        ),
        pytest.param(_expire, False, id="expiry"),
        pytest.param(_evict, False, id="eviction"),
        pytest.param(lambda _manager, _session_key: run_process_shutdown_closers(), False, id="shutdown"),
    ],
)
async def test_unread_turns_count_when_their_session_closes(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
    close: Callable[[claude_agent_module._ClaudeSessionManager, claude_agent_module._SessionKey], Awaitable[object]],
    stopped: bool,
) -> None:
    """Complete turns no call read, such as a stopped call's answer, count toward its requester at session close."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    monkeypatch.setattr(claude_agent_module, "_SWEEP_INTERVAL_SECONDS", 0)
    turns = [[_ECHO, _claude_response("claude-sonnet-5-6", "msg-1", 1000), _claude_result(200)], [_ECHO]]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", turns)

    async def answer_then_close() -> None:
        [session] = fake_manager._sessions.values()
        client = cast("_ScriptedClaudeSDKClient", session.process.client)
        closing = asyncio.create_task(close(fake_manager, session.key))
        await _until(session.process.close_requested.is_set)
        # Still in the SDK's buffer as the session stops: the stopped call's answer, a turn Claude Code ran on its
        # own, and the start of another.
        for message in [
            _claude_response("claude-sonnet-5-6", "msg-2", 500),
            _claude_result(60),
            _BACKGROUND_NOTE,
            _self_started_result(30),
            _claude_response("claude-sonnet-5-6", "msg-4", 700),
        ]:
            client.stream.put_nowait(message)
        if stopped:
            # A stopped reply stops the call that closes the session, which the session's close outlives.
            closing.cancel()
        await asyncio.gather(closing, return_exceptions=True)
        await wait_for_background_tasks(owner=fake_manager)
        assert not client.connected

    _replies, rows = await _send_metered_turns(
        tmp_path,
        ["@alice:localhost", "@bob:localhost"],
        stop_last=True,
        after=answer_then_close,
    )

    assert rows == [
        ("@alice:localhost", "claude-sonnet-5-6", 1000, 200, 0, 0),
        ("@bob:localhost", "claude-sonnet-5-6", 800, 90, 0, 0),
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("blocking_prompt_client")
async def test_shutdown_leaves_a_session_that_a_call_still_uses(
    fake_manager: claude_agent_module._ClaudeSessionManager,
) -> None:
    """Shutdown closes the idle sessions without waiting for a call it leaves running, such as an API request's."""
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)
    await _in_call(run_context, tools.claude_agent_write(action="send", prompt="quick", session_label="idle"))
    [idle_client] = _FakeClaudeSDKClient.instances

    running = asyncio.create_task(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="hold", session_label="busy")),
    )
    try:
        await asyncio.wait_for(_BlockingPromptFakeClaudeSDKClient.blocked_query_started.wait(), timeout=5)
        [_, busy_client] = _FakeClaudeSDKClient.instances
        await asyncio.wait_for(run_process_shutdown_closers(), timeout=5)
        assert {key.label for key in fake_manager._sessions} == {"busy"}
        assert not idle_client.connected
        assert busy_client.connected
    finally:
        _BlockingPromptFakeClaudeSDKClient.release_blocked_query.set()
        await asyncio.wait_for(running, timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_sessions", [200, 1], ids=["beside-it", "evicted-by-it"])
async def test_shutdown_does_not_wait_for_a_session_that_a_call_still_opens(
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    max_sessions: int,
) -> None:
    """Shutdown closes the idle sessions while a call it leaves running, such as an API request's, still opens one."""
    tools = _shared_tools(api_key="sk-test", max_sessions=max_sessions)
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)
    await _in_call(run_context, tools.claude_agent_write(action="send", prompt="quick", session_label="idle"))
    [idle_client] = _FakeClaudeSDKClient.instances
    connecting = asyncio.Event()
    release = asyncio.Event()

    async def connect_slowly(client: _FakeClaudeSDKClient) -> None:
        connecting.set()
        await release.wait()
        client.connected = True

    monkeypatch.setattr(_FakeClaudeSDKClient, "connect", connect_slowly)
    opening = asyncio.create_task(
        _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello", session_label="new")),
    )
    try:
        await asyncio.wait_for(connecting.wait(), timeout=5)
        await asyncio.wait_for(run_process_shutdown_closers(), timeout=5)
        assert not idle_client.connected
    finally:
        release.set()
        await asyncio.wait_for(opening, timeout=5)


@pytest.mark.asyncio
async def test_shutdown_waits_for_a_close_the_idle_sweep_started(
    fake_manager: claude_agent_module._ClaudeSessionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown waits for the sweep's close of an expired session, which counts the turns no call read."""
    monkeypatch.setattr(claude_agent_module, "_SWEEP_INTERVAL_SECONDS", 0)
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)
    await _in_call(run_context, tools.claude_agent_write(action="send", prompt="hello"))
    [session] = fake_manager._sessions.values()
    client = cast("_FakeClaudeSDKClient", session.process.client)
    release = asyncio.Event()
    disconnect = client.disconnect

    async def disconnect_slowly() -> None:
        await release.wait()
        await disconnect()

    monkeypatch.setattr(client, "disconnect", disconnect_slowly)
    try:
        session.last_used_at -= session.ttl_seconds + 1
        await _until(session.process.close_requested.is_set)

        shutdown = asyncio.create_task(run_process_shutdown_closers())
        done, _pending = await asyncio.wait({shutdown}, timeout=0.2)
        assert not done
    finally:
        release.set()
    await asyncio.wait_for(shutdown, timeout=5)
    assert not client.connected
    assert not [task for task in asyncio.all_tasks() if task.get_name() == "claude_session_close"]


@pytest.mark.asyncio
async def test_claude_turn_that_switches_models_counts_each_model(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn can continue on another model; output, reported only per turn, goes to the model that finished it."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    turn = [
        _ECHO,
        _claude_response("claude-opus-5-6", "msg-1", 1000, cache_reads=4000),
        _claude_response("claude-sonnet-5-6", "msg-2", 300),
        _claude_result(150),
    ]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [turn])

    _replies, rows = await _send_metered_turns(tmp_path, ["@user:localhost"])

    assert rows == [
        ("@user:localhost", "claude-opus-5-6", 1000, 0, 4000, 0),
        ("@user:localhost", "claude-sonnet-5-6", 300, 150, 0, 0),
    ]


@pytest.mark.asyncio
async def test_claude_turn_counts_responses_that_sent_no_message(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty response that Claude Code retries sends no message, but the turn's result still counts it."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    turn = [
        _ECHO,
        _claude_response("claude-sonnet-5-6", "msg-1", 1000, cache_reads=4000),
        _claude_result(200, input_tokens=1600, cache_reads=9000),
    ]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [turn])

    _replies, rows = await _send_metered_turns(tmp_path, ["@user:localhost"])

    assert rows == [("@user:localhost", "claude-sonnet-5-6", 1600, 200, 9000, 0)]


@pytest.mark.asyncio
async def test_claude_turn_without_messages_counts_toward_the_session_model(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn whose responses all sent no message is counted under the model the session was started with."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    monkeypatch.setattr(
        _ScriptedClaudeSDKClient,
        "turns",
        [[_ECHO, _claude_result(4, input_tokens=6000, cache_reads=18000)]],
    )

    _replies, rows = await _send_metered_turns(tmp_path, ["@user:localhost"], model="claude-sonnet-5-6")

    assert rows == [("@user:localhost", "claude-sonnet-5-6", 6000, 4, 18000, 0)]


@pytest.mark.asyncio
async def test_claude_turn_that_reported_no_usage_records_none(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn whose result reports only zeroes and that sent no message records no usage."""
    recorded: list[object] = []

    async def record(*args: object, **_kwargs: object) -> None:
        recorded.append(args)

    monkeypatch.setattr(claude_agent_module, "record_helper_usage", record)
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [[_ECHO, _claude_result(0)]])

    await _send_metered_turns(tmp_path, ["@user:localhost"], model="claude-sonnet-5-6")

    assert recorded == []


@pytest.mark.asyncio
async def test_claude_turn_usage_counts_toward_api_requester(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An OpenAI-compatible request's Claude Code turn counts toward the API requester."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    turns = [[_ECHO, _claude_response("claude-sonnet-5-6", "msg-1", 1000), _claude_result(200)]]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", turns)

    _replies, rows = await _send_metered_turns(tmp_path, ["@api:localhost"], api_requests=True)

    assert rows == [("@api:localhost", "claude-sonnet-5-6", 1000, 200, 0, 0)]


@pytest.mark.asyncio
async def test_claude_reply_survives_a_failed_usage_write(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude has already done the work, so a usage write failure must not hide its reply."""

    async def fail_to_record(*_args: object, **_kwargs: object) -> None:
        msg = "database is locked"
        raise RuntimeError(msg)

    monkeypatch.setattr(claude_agent_module, "record_helper_usage", fail_to_record)
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    turns = [[_ECHO, _claude_response("claude-sonnet-5-6", "msg-1", 1000), _claude_result(200)]]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", turns)

    replies, rows = await _send_metered_turns(tmp_path, ["@user:localhost"])

    assert replies[0].startswith("Fixed it")
    assert rows == []


@pytest.mark.asyncio
async def test_claude_turn_ending_in_an_api_error_keeps_its_model(
    tmp_path: Path,
    fake_manager: claude_agent_module._ClaudeSessionManager,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude Code's placeholder error message names no real model, so the turn keeps the model it ran on."""
    monkeypatch.setattr(process_module, "ClaudeSDKClient", _ScriptedClaudeSDKClient)
    turn = [
        _ECHO,
        _claude_response("claude-sonnet-5-6", "msg-1", 1000),
        # Claude Code reports a request that failed every retry as a placeholder message.
        _claude_response("<synthetic>", "msg-2", 0, text="API Error: Overloaded"),
        _claude_result(200),
    ]
    monkeypatch.setattr(_ScriptedClaudeSDKClient, "turns", [turn])

    _replies, rows = await _send_metered_turns(tmp_path, ["@user:localhost"])

    assert rows == [("@user:localhost", "claude-sonnet-5-6", 1000, 200, 0, 0)]


@pytest.mark.asyncio
async def test_claude_agent_write_validates_action_and_params_before_side_effects(
    fake_manager: claude_agent_module._ClaudeSessionManager,
) -> None:
    """Invalid actions, missing prompt, and cross-action params are rejected without creating sessions."""
    tools = _shared_tools(api_key="sk-test")
    run_context = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None)

    assert "Unsupported claude_agent_write action" in await _in_call(
        run_context,
        tools.claude_agent_write(action="nope"),  # type: ignore[arg-type]
    )
    assert await _in_call(run_context, tools.claude_agent_write(action="send")) == "Prompt is required."
    assert await _in_call(run_context, tools.claude_agent_write(action="send", prompt="   ")) == "Prompt is required."
    assert "'prompt'" in await _in_call(run_context, tools.claude_agent_write(action="start", prompt="hi"))
    assert "'prompt'" in await _in_call(run_context, tools.claude_agent_write(action="interrupt", prompt="hi"))
    assert "'resume'" in await _in_call(run_context, tools.claude_agent_write(action="interrupt", resume="r1"))
    assert "'fork_session'" in await _in_call(run_context, tools.claude_agent_write(action="end", fork_session=False))
    assert not fake_manager._sessions

    # Existing session with resume/fork_session guides callers to claude_agent_write(action="end").
    await _in_call(run_context, tools.claude_agent_write(action="start"))
    conflict = await _in_call(run_context, tools.claude_agent_write(action="start", resume="r1"))
    assert 'claude_agent_write(action="end")' in conflict

    from mindroom.tool_system.toolkits import adapt_toolkit  # noqa: PLC0415

    offered = {fn.name: fn for fn in adapt_toolkit(tools).functions}
    assert (
        offered["claude_agent_read"].offer_background_after,
        offered["claude_agent_read"].offer_output_path,
    ) == (
        False,
        False,
    )
    assert (offered["claude_agent_write"].offer_background_after, offered["claude_agent_write"].offer_output_path) == (
        True,
        True,
    )
