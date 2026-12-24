"""Tests for the agent delegation tool (DelegateTools toolkit)."""

from __future__ import annotations

import inspect
import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

import mindroom.tools  # noqa: F401
from mindroom.agent_descriptions import describe_agent
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.agents import create_agent
from mindroom.ai import TurnResult
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.constants import MAX_DELEGATION_DEPTH, resolve_runtime_paths
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation.state import DELEGATE_TOOLKIT_FUNCTIONS, DELEGATION_FUNCTIONS
from mindroom.knowledge.utils import _KnowledgeResolution
from mindroom.matrix.state import MatrixState
from mindroom.message_target import MessageTarget
from mindroom.thread_models import set_thread_model_override
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_workspace_root_path
from tests.access_schema_support import refresh_memberships, with_responder_access
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.delegation_helpers import (
    _delegate_runtime_context,
    _runtime_paths,
    default_delegation_executor,
    direct_failure_text,
)
from tests.fakes.knowledge import RecordingRefreshScheduler, published_index_lookup
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
)
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.knowledge.registry import PublishedIndexResolution
    from mindroom.response_turn import ResponseTurnContext


def _make_config(agents: dict[str, AgentConfig]) -> Config:
    """Create a minimal Config with the given agents."""
    return Config(
        agents=agents,
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
    )


def _bind_runtime_paths(config: Config, storage_path: Path) -> Config:
    return bind_runtime_paths(config, _runtime_paths(storage_path))


def _assert_unretained_result_with_receipt(result: object, expected_content: str) -> None:
    # These mock child responses return text without a terminal run record.
    delivery = json.loads(direct_failure_text(result))
    reason = "Delegated run ended without a retained terminal outcome."
    partial = f"\n\nPartial text (not a final answer):\n{expected_content}" if expected_content else ""
    assert delivery["result"] == f"{reason}{partial}"
    assert delivery["runtime"]["status"] == "failed"
    assert delivery["receipt"].startswith("Delegation ")
    assert " record: " in delivery["receipt"]


class TestDelegateTools:
    """Tests for the DelegateTools Toolkit."""

    @pytest.fixture
    def config(self) -> Config:
        """Create a test config with leader, code, and research agents."""
        return _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Orchestrate tasks",
                    delegate_to=["code", "research"],
                ),
                "code": AgentConfig(
                    display_name="CodeAgent",
                    role="Generate code",
                    tools=["file"],
                ),
                "research": AgentConfig(
                    display_name="ResearchAgent",
                    role="Research topics",
                    tools=["duckduckgo"],
                ),
            },
        )

    @pytest.fixture
    def tools(self, tmp_path: Path, config: Config) -> Iterator[DelegateTools]:
        """Create a DelegateTools instance for testing."""
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
        )
        with tool_runtime_context(_delegate_runtime_context(config, runtime_paths)):
            yield DelegateTools(
                agent_name="leader",
                runtime_paths=runtime_paths,
                config=config,
                workspace_root=agent_workspace_root_path(runtime_paths.storage_root, "leader"),
                delegation_depth=0,
                delegation_executor=default_delegation_executor(),
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("background", [False, True], ids=["direct", "background"])
    async def test_delegation_requires_its_executor(self, tmp_path: Path, config: Config, background: bool) -> None:
        """A build without execution callbacks cannot run a child, even for an authorized caller."""
        with_responder_access(config, "code", users=["@alice:example.org"])
        runtime_paths = _runtime_paths(tmp_path)
        tools = DelegateTools("leader", runtime_paths, config, tmp_path)
        if background:
            with pytest.raises(RuntimeError, match="Background delegation requires a delegation job builder"):
                await tools.managed_job(
                    "run_subagent",
                    {"agent_name": "code", "task": "Do work"},
                    job_id="job-1",
                    runtime=MagicMock(),
                )
        else:
            with (
                tool_runtime_context(_delegate_runtime_context(config, runtime_paths)),
                pytest.raises(RuntimeError, match="Direct delegation requires a direct child response runner"),
            ):
                await tools.run_subagent(agent_name="code", task="Do work")

    def test_toolkit_name(self, tools: DelegateTools) -> None:
        """Test that the toolkit is registered with the correct name."""
        assert tools.name == "delegate"

    def test_toolkit_offers_exactly_the_delegation_functions(
        self,
        tools: DelegateTools,
        config: Config,
        tmp_path: Path,
    ) -> None:
        """Only a caller with managed jobs gets steering, after the two delegation functions."""
        assert tuple(tools.functions) == DELEGATION_FUNCTIONS
        assert builtin_tool_registry().entries["delegate"].function_names == DELEGATE_TOOLKIT_FUNCTIONS

        context = get_tool_runtime_context()
        assert context is not None
        with patch("mindroom.custom_tools.delegate.get_background_runtime", return_value=MagicMock()):
            background = DelegateTools(
                "leader",
                context.runtime_paths,
                config,
                tmp_path,
                execution_identity=context.execution_identity,
                calls_as_jobs=True,
            )
        assert (
            tuple(background.functions)
            == DELEGATE_TOOLKIT_FUNCTIONS
            == (
                "run_subagent",
                "continue_subagent",
                "steer_subagent",
            )
        )
        steer = toolkit_offers(background, "steer_subagent")
        assert steer.offer_background_after is False
        assert steer.offer_output_path is False

    def test_schema_requires_task_and_title_and_allows_omitted_or_null_agent_name(self, tools: DelegateTools) -> None:
        """The model must be able to request a self subagent using only its task and the title people see it by."""
        function = toolkit_offers(tools, "run_subagent")
        assert function.parameters["required"] == ["task", "title"]
        assert function.parameters["properties"]["title"]["type"] == "string"
        # Existing positional calls such as run_subagent(task, "helper") still bind agent_name.
        parameters = inspect.signature(DelegateTools.run_subagent).parameters
        assert list(parameters)[1:3] == ["task", "agent_name"]
        assert parameters["title"].kind is inspect.Parameter.KEYWORD_ONLY
        assert function.parameters["properties"]["agent_name"]["type"] == "string"
        assert "anyOf" not in function.parameters["properties"]["agent_name"]
        assert function.parameters["properties"]["model"]["type"] == "string"
        assert "anyOf" not in function.parameters["properties"]["model"]

    def test_continue_subagent_schema(self, tools: DelegateTools) -> None:
        """Continuation has two required string arguments, without a conditional target."""
        function = toolkit_offers(tools, "continue_subagent")
        assert function.parameters["required"] == ["subagent_id", "message"]
        assert set(function.parameters["properties"]) == {"subagent_id", "message", "model", "max_cost_usd"}
        assert function.parameters["properties"]["subagent_id"]["type"] == "string"
        assert function.parameters["properties"]["message"]["type"] == "string"
        assert "as in run_subagent" in function.parameters["properties"]["model"]["description"]

    def test_instructions_contain_agent_descriptions(self, tools: DelegateTools) -> None:
        """Test that toolkit instructions describe available delegation targets."""
        instructions = tools.instructions
        assert instructions is not None
        assert "code" in instructions
        assert "research" in instructions
        assert "Generate code" in instructions
        assert "Research topics" in instructions

    def test_model_facing_tool_description_lists_allowed_targets(self, tools: DelegateTools) -> None:
        """Test that the model-visible function description includes delegation targets."""
        function = toolkit_offers(tools, "run_subagent")
        assert function.description is not None
        assert "New child; allowed: code, research." in function.description
        assert "tools/workspace/memory, not this conversation" in function.description
        assert "Waits inline; no new Matrix thread." in function.description
        assert "omit/null for yourself if allowed" in function.parameters["properties"]["agent_name"]["description"]

    @pytest.mark.asyncio
    async def test_delegate_to_unknown_agent(self, tools: DelegateTools) -> None:
        """Test that delegating to an unknown agent returns an error."""
        result = await tools.run_subagent(agent_name="unknown_agent", task="do something")
        assert direct_failure_text(result) == "Cannot delegate to 'unknown_agent'. Allowed subagents: code, research."

    @pytest.mark.asyncio
    @pytest.mark.parametrize("task", ["", "   "])
    async def test_delegate_blank_task(self, tools: DelegateTools, task: str) -> None:
        """Delegating an empty or whitespace-only task returns an error."""
        result = await tools.run_subagent(agent_name="code", task=task)
        assert "Cannot delegate an empty task" in direct_failure_text(result)

    @pytest.mark.asyncio
    async def test_restricted_delegation_fails_closed_without_runtime_context(
        self,
        tmp_path: Path,
        config: Config,
    ) -> None:
        """A restricted target cannot be delegated without requester authorization state."""
        with_responder_access(config, "code", users=["@alice:example.org"])
        tools = DelegateTools(
            agent_name="leader",
            runtime_paths=resolve_runtime_paths(
                config_path=tmp_path / "config.yaml",
                storage_path=tmp_path,
            ),
            config=config,
            workspace_root=agent_workspace_root_path(tmp_path, "leader"),
            delegation_depth=0,
            delegation_executor=default_delegation_executor(),
        )

        with patch("mindroom.ai.ai_response", new_callable=AsyncMock) as mock_ai_response:
            result = await tools.run_subagent(agent_name="code", task="Write a hello world program")

        assert "requester authorization is unavailable" in direct_failure_text(result)
        mock_ai_response.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("enforce_turn_authorization")
    async def test_delegation_uses_live_runtime_authorization_after_config_reload(
        self,
        tmp_path: Path,
        config: Config,
    ) -> None:
        """A long-lived delegate toolkit must enforce the current runtime policy."""
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
        )
        tools = DelegateTools(
            agent_name="leader",
            runtime_paths=runtime_paths,
            config=config,
            workspace_root=agent_workspace_root_path(runtime_paths.storage_root, "leader"),
            delegation_depth=0,
            delegation_executor=default_delegation_executor(),
        )
        replacement_config = config.model_copy(deep=True)
        with_responder_access(replacement_config, "code", users=[])
        runtime_context = make_test_tool_runtime_context(
            agent_name="leader",
            target=MessageTarget(
                room_id="!room:example.org",
                source_thread_id=None,
                resolved_thread_id=None,
                reply_to_event_id=None,
                session_id="!room:example.org",
            ),
            requester_id="@alice:example.org",
            client=MagicMock(),
            config=config,
            config_provider=lambda: replacement_config,
            runtime_paths=runtime_paths,
            relations=make_relation_lookup(),
            conversation_reader=make_conversation_reader_mock(),
        )

        with (
            tool_runtime_context(runtime_context),
            patch("mindroom.ai.ai_response", new_callable=AsyncMock) as mock_ai_response,
        ):
            result = await tools.run_subagent(agent_name="code", task="Write a hello world program")

        assert "not allowed to reply" in direct_failure_text(result)
        mock_ai_response.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_delegation_invokes_child_and_returns_its_text(self, tools: DelegateTools) -> None:
        """Delegation invokes the configured child and returns what its response runner produced."""
        with patch(
            "mindroom.ai.ai_response",
            new_callable=AsyncMock,
            return_value=TurnResult("Here is the generated code: print('hello')"),
        ) as mock_ai_response:
            result = await tools.run_subagent(agent_name="code", task="Write a hello world program")

            assert mock_ai_response.await_count == 1
            call_ctx = mock_ai_response.await_args.args[0]
            assert call_ctx.entity_label == "code"
            assert call_ctx.prompt == "Write a hello world program"
            assert mock_ai_response.await_args.args[1] == tools._runtime_paths
            assert mock_ai_response.await_args.args[2] == tools._config
            assert call_ctx.knowledge is None
            assert call_ctx.requester_id == "@alice:example.org"
            assert call_ctx.include_interactive_questions is False
            identity = call_ctx.execution_identity
            assert identity.agent_name == "code"
            assert identity.session_id == call_ctx.session_id
            assert identity.requester_id == call_ctx.requester_id
            assert call_ctx.delegation_depth == 1
            assert call_ctx.session_id.startswith("delegate:leader:code:")
            _assert_unretained_result_with_receipt(result, "Here is the generated code: print('hello')")

    @pytest.mark.asyncio
    async def test_delegation_accepts_requester_authorized_by_grant_room(self, tmp_path: Path) -> None:
        """Direct delegated runs should consume the same shared room-membership reply policy."""
        config = with_responder_access(
            Config(
                agents={
                    "leader": AgentConfig(
                        display_name="Leader",
                        role="Lead",
                        rooms=["grant"],
                        delegate_to=["worker"],
                    ),
                    "worker": AgentConfig(
                        display_name="Worker",
                        role="Work",
                        rooms=["grant"],
                    ),
                },
                models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
            ),
            "worker",
            members_of_rooms=["grant"],
        )
        config = _bind_runtime_paths(config, tmp_path)
        runtime_paths = runtime_paths_for(config)
        grant_room_id = "!grant:example.org"
        state = MatrixState.load(runtime_paths=runtime_paths)
        state.add_room("grant", grant_room_id, "#grant:example.org", "Grant")
        save_matrix_state(state, runtime_paths)
        client = AsyncMock(spec=nio.AsyncClient)
        client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[grant_room_id])
        client.joined_members.return_value = nio.JoinedMembersResponse(
            members=[nio.RoomMember("@alice:example.org", None, None)],
            room_id=grant_room_id,
        )
        memberships = AgentReplyMembershipIndex()
        await refresh_memberships(memberships, config, runtime_paths, client)
        tools = DelegateTools(
            agent_name="leader",
            runtime_paths=runtime_paths,
            config=config,
            workspace_root=agent_workspace_root_path(runtime_paths.storage_root, "leader"),
            delegation_depth=0,
            delegation_executor=default_delegation_executor(),
        )
        runtime_context = make_test_tool_runtime_context(
            agent_name="leader",
            target=MessageTarget(
                room_id="!dm:example.org",
                source_thread_id=None,
                resolved_thread_id=None,
                reply_to_event_id=None,
                session_id="!dm:example.org",
            ),
            requester_id="@alice:example.org",
            client=client,
            config=config,
            runtime_paths=runtime_paths,
            relations=make_relation_lookup(),
            conversation_reader=make_conversation_reader_mock(),
            agent_reply_memberships=memberships,
        )

        with (
            tool_runtime_context(runtime_context),
            patch(
                "mindroom.ai.ai_response",
                new_callable=AsyncMock,
                return_value=TurnResult("done"),
            ) as mock_ai_response,
        ):
            result = await tools.run_subagent(agent_name="worker", task="do work")

        _assert_unretained_result_with_receipt(result, "done")
        mock_ai_response.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_unretained_delegation_with_no_content_does_not_report_a_partial(self, tools: DelegateTools) -> None:
        """Return a failed envelope with just the cause when neither a terminal record nor partial text was retained."""
        with patch(
            "mindroom.ai.ai_response",
            new_callable=AsyncMock,
            return_value=TurnResult(""),
        ):
            result = await tools.run_subagent(agent_name="code", task="Do something")
            _assert_unretained_result_with_receipt(result, "")

    @pytest.mark.asyncio
    async def test_delegation_error_handling(self, tools: DelegateTools) -> None:
        """Exceptions during delegation are returned as tool failures with their error text."""
        with patch(
            "mindroom.ai.ai_response",
            side_effect=RuntimeError("Delegated run failed"),
        ):
            result = await tools.run_subagent(agent_name="code", task="Do something")
            text = direct_failure_text(result)
            assert "Delegation to 'code' failed" in text
            assert "Delegated run failed" in text

    @pytest.mark.asyncio
    async def test_delegation_depth_increments(self, tmp_path: Path, config: Config) -> None:
        """Verify that delegation_depth is passed through correctly."""
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
        )
        tools = DelegateTools(
            agent_name="leader",
            runtime_paths=runtime_paths,
            config=config,
            workspace_root=agent_workspace_root_path(runtime_paths.storage_root, "leader"),
            delegation_depth=1,
            delegation_executor=default_delegation_executor(),
        )

        with (
            tool_runtime_context(_delegate_runtime_context(config, runtime_paths)),
            patch(
                "mindroom.ai.ai_response",
                new_callable=AsyncMock,
                return_value=TurnResult("done"),
            ) as mock_ai_response,
        ):
            await tools.run_subagent(agent_name="code", task="task")
            assert mock_ai_response.await_args.args[0].delegation_depth == 2

    @pytest.mark.asyncio
    async def test_delegate_threads_explicit_config_path(
        self,
        config: Config,
        tmp_path: Path,
    ) -> None:
        """Delegated agents should inherit the orchestrator-owned config path."""
        config.agents["code"].tools = ["self_config"]
        config_path = tmp_path / "custom-config.yaml"
        runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path)
        tools = DelegateTools(
            agent_name="leader",
            runtime_paths=runtime_paths,
            config=config,
            workspace_root=agent_workspace_root_path(runtime_paths.storage_root, "leader"),
            delegation_depth=0,
            delegation_executor=default_delegation_executor(),
        )

        with (
            tool_runtime_context(_delegate_runtime_context(config, runtime_paths)),
            patch(
                "mindroom.ai.ai_response",
                new_callable=AsyncMock,
                return_value=TurnResult("done"),
            ) as mock_ai_response,
        ):
            await tools.run_subagent(agent_name="code", task="update yourself")
            assert mock_ai_response.await_args.args[1] == runtime_paths


class TestDelegateKnowledge:
    """Test that delegated agents receive their configured knowledge bases."""

    @pytest.mark.asyncio
    async def test_delegation_resolves_knowledge(self, tmp_path: Path) -> None:
        """Delegated agent with knowledge_bases should receive knowledge."""
        config = Config(
            agents={
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["researcher"],
                ),
                "researcher": AgentConfig(
                    display_name="Researcher",
                    role="Research with knowledge",
                    knowledge_bases=["docs"],
                ),
            },
            models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
            knowledge_bases={"docs": {"path": "./docs"}},
        )
        config = _bind_runtime_paths(config, tmp_path)
        runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
        tools = DelegateTools(
            agent_name="leader",
            runtime_paths=runtime_paths,
            config=config,
            workspace_root=agent_workspace_root_path(runtime_paths.storage_root, "leader"),
            delegation_depth=0,
            delegation_executor=default_delegation_executor(),
        )

        mock_knowledge = MagicMock()
        with (
            tool_runtime_context(_delegate_runtime_context(config, runtime_paths)),
            patch(
                "mindroom.ai.resolve_agent_knowledge_access_async",
                new_callable=AsyncMock,
                return_value=_KnowledgeResolution(knowledge=mock_knowledge),
            ) as mock_get,
            patch(
                "mindroom.ai.ai_response",
                new_callable=AsyncMock,
                return_value=TurnResult("Found relevant docs"),
            ) as mock_ai_response,
        ):
            result = await tools.run_subagent(agent_name="researcher", task="Find info about X")

            mock_get.assert_awaited_once()
            args, kwargs = mock_get.await_args
            assert args == ("researcher", config, runtime_paths)
            identity = kwargs["execution_identity"]
            assert identity.agent_name == "researcher"
            assert identity == mock_ai_response.await_args.args[0].execution_identity
            ai_ctx = mock_ai_response.await_args.args[0]
            assert ai_ctx.entity_label == "researcher"
            assert mock_ai_response.await_args.args[2] == config
            assert mock_ai_response.await_args.args[1] == runtime_paths
            assert ai_ctx.knowledge is mock_knowledge
            assert ai_ctx.include_interactive_questions is False
            assert ai_ctx.delegation_depth == 1
            _assert_unretained_result_with_receipt(result, "Found relevant docs")

    @pytest.mark.asyncio
    async def test_delegation_schedules_initial_load_for_unready_shared_base(self, tmp_path: Path) -> None:
        """Delegation should trigger the shared-base initial load when the published index is still initializing."""
        refresh_scheduler = RecordingRefreshScheduler()

        def fake_lookup_knowledge_for_base(base_id: str, **_kwargs: object) -> PublishedIndexResolution:
            return published_index_lookup(
                base_id,
                None,
                storage_root=str(tmp_path),
                knowledge_path=str(tmp_path / base_id),
            )

        config = Config(
            agents={
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["researcher"],
                ),
                "researcher": AgentConfig(
                    display_name="Researcher",
                    role="Research with knowledge",
                    knowledge_bases=["docs"],
                ),
            },
            models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
            knowledge_bases={"docs": {"path": "./docs"}},
        )
        config = _bind_runtime_paths(config, tmp_path)
        build = create_agent(
            "leader",
            config=config,
            runtime_paths=runtime_paths_for(config),
            execution_identity=None,
            include_interactive_questions=False,
            refresh_scheduler=refresh_scheduler,
            knowledge=None,
            model=turn_model(config, runtime_paths_for(config), "leader"),
            plugins=config_plugins(config, runtime_paths_for(config)),
            delegation_executor=default_delegation_executor(),
        )
        run_subagent = next(
            function
            for toolkit in build.spec.toolkits
            if toolkit.name == "delegate"
            for function in toolkit.functions
            if function.name == "run_subagent"
        )

        with (
            tool_runtime_context(_delegate_runtime_context(config, runtime_paths_for(config))),
            patch("mindroom.knowledge.utils._lookup_knowledge_for_base", side_effect=fake_lookup_knowledge_for_base),
            patch(
                "mindroom.ai.ai_response",
                new_callable=AsyncMock,
                return_value=TurnResult("Found relevant docs"),
            ),
        ):
            result = await run_subagent.entrypoint(agent_name="researcher", task="Find info about X")

        _assert_unretained_result_with_receipt(result, "Found relevant docs")
        assert refresh_scheduler.scheduled_base_ids == ["docs"]

    @pytest.mark.asyncio
    async def test_delegation_without_knowledge_passes_none(self, tmp_path: Path) -> None:
        """Delegated agent without knowledge_bases should receive knowledge=None."""
        config = _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["worker"],
                ),
                "worker": AgentConfig(display_name="Worker", role="Work"),
            },
        )
        config = _bind_runtime_paths(config, tmp_path)
        runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
        tools = DelegateTools(
            agent_name="leader",
            runtime_paths=runtime_paths,
            config=config,
            workspace_root=agent_workspace_root_path(runtime_paths.storage_root, "leader"),
            delegation_depth=0,
            delegation_executor=default_delegation_executor(),
        )

        with (
            tool_runtime_context(_delegate_runtime_context(config, runtime_paths)),
            patch(
                "mindroom.ai.ai_response",
                new_callable=AsyncMock,
                return_value=TurnResult("done"),
            ) as mock_ai_response,
        ):
            await tools.run_subagent(agent_name="worker", task="do work")
            assert mock_ai_response.await_args.args[0].entity_label == "worker"
            assert mock_ai_response.await_args.args[0].knowledge is None

    @pytest.mark.asyncio
    async def test_private_target_runs_under_the_running_calls_identity(self, tmp_path: Path) -> None:
        """A private target runs under the running call's identity, not the one the toolkit was built with."""
        config = _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["worker"],
                ),
                "worker": AgentConfig(
                    display_name="Worker",
                    role="Work",
                    private=AgentPrivateConfig(per="user_agent", root="mind_data"),
                ),
            },
        )
        config = _bind_runtime_paths(config, tmp_path)
        runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
        execution_identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="leader",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id="$thread",
            resolved_thread_id="$thread",
            session_id="session-1",
        )
        tools = DelegateTools(
            agent_name="leader",
            runtime_paths=runtime_paths,
            config=config,
            workspace_root=agent_workspace_root_path(runtime_paths.storage_root, "leader"),
            execution_identity=replace(
                execution_identity,
                thread_id="$built",
                resolved_thread_id="$built",
                session_id="built-session",
            ),
            delegation_depth=0,
            delegation_executor=default_delegation_executor(),
        )
        with (
            tool_runtime_context(
                _delegate_runtime_context(
                    config,
                    runtime_paths,
                    execution_identity=execution_identity,
                ),
            ),
            patch(
                "mindroom.ai.ai_response",
                new_callable=AsyncMock,
                return_value=TurnResult("done"),
            ) as mock_ai_response,
        ):
            await tools.run_subagent(agent_name="worker", task="do work")
        call_ctx = mock_ai_response.await_args.args[0]
        assert call_ctx.entity_label == "worker"
        assert mock_ai_response.await_args.args[2] == config
        assert mock_ai_response.await_args.args[1] == runtime_paths
        delegated_identity = call_ctx.execution_identity
        assert delegated_identity is not execution_identity
        assert delegated_identity is not None
        assert delegated_identity.agent_name == "worker"
        assert delegated_identity.requester_id == "@alice:example.org"
        assert delegated_identity.room_id == "!room:example.org"
        assert delegated_identity.thread_id == "$thread"
        assert delegated_identity.session_id == call_ctx.session_id
        assert delegated_identity.session_id.startswith("delegate:leader:worker:")
        assert call_ctx.room_id == "!room:example.org"
        assert call_ctx.requester_id == "@alice:example.org"
        assert call_ctx.delegation_depth == 1

    @pytest.mark.asyncio
    async def test_delegation_rebinds_runtime_context_for_child_agent(self, tmp_path: Path) -> None:
        """Nested runs rebind identity while retaining the parent channel's tool policy."""
        config = _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["worker"],
                ),
                "worker": AgentConfig(
                    display_name="Worker",
                    role="Work",
                ),
            },
        )
        config = _bind_runtime_paths(config, tmp_path)
        runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
        execution_identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="leader",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id="$thread",
            resolved_thread_id="$thread",
            session_id="session-1",
        )
        tools = DelegateTools(
            agent_name="leader",
            runtime_paths=runtime_paths,
            config=config,
            workspace_root=agent_workspace_root_path(runtime_paths.storage_root, "leader"),
            execution_identity=execution_identity,
            delegation_depth=0,
            delegation_executor=default_delegation_executor(),
        )
        tool_function_filter = MagicMock(return_value=True)
        runtime_context = make_test_tool_runtime_context(
            agent_name="leader",
            target=MessageTarget(
                room_id="!room:example.org",
                source_thread_id="$thread",
                resolved_thread_id="$thread",
                reply_to_event_id=None,
                session_id="session-1",
            ),
            requester_id="@alice:example.org",
            client=MagicMock(),
            config=config,
            runtime_paths=runtime_paths,
            relations=make_relation_lookup(),
            conversation_reader=make_conversation_reader_mock(),
            correlation_id="corr-parent",
            tool_function_filter=tool_function_filter,
        )

        async def fake_ai_response(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
            context = get_tool_runtime_context()
            assert context is not None
            assert context.agent_name == "worker"
            assert context.session_id == ctx.session_id
            assert context.room_id == "!room:example.org"
            assert ctx.room_id == "!room:example.org"
            assert context.correlation_id == "corr-parent"
            assert ctx.correlation_id == "corr-parent"
            assert context.active_model_name == "default"
            assert context.tool_function_filter is tool_function_filter
            assert ctx.tool_function_filter is tool_function_filter
            return TurnResult("done")

        with (
            tool_runtime_context(runtime_context),
            patch("mindroom.ai.ai_response", new=AsyncMock(side_effect=fake_ai_response)),
        ):
            result = await tools.run_subagent(agent_name="worker", task="do work")

        _assert_unretained_result_with_receipt(result, "done")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("thread_model_name", "model", "expected_model_name"),
        [
            (None, None, "large"),
            ("default", None, "default"),
            (None, "default", "default"),
            ("default", "large", "large"),
        ],
    )
    async def test_delegation_rebinds_resolved_model_for_child_agent(
        self,
        tmp_path: Path,
        thread_model_name: str | None,
        model: str | None,
        expected_model_name: str,
    ) -> None:
        """The child and its tools share explicit-over-thread-over-room model precedence."""
        config = Config(
            agents={
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["worker"],
                    model="default",
                ),
                "worker": AgentConfig(
                    display_name="Worker",
                    role="Work",
                    model="default",
                ),
            },
            defaults=DefaultsConfig(tools=[]),
            room_models={"!room:example.org": "large"},
            models={
                "default": ModelConfig(provider="openai", id="default-model", context_window=8_000),
                "large": ModelConfig(provider="openai", id="large-model", context_window=48_000),
            },
        )
        config = _bind_runtime_paths(config, tmp_path)
        runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
        if thread_model_name is not None:
            set_thread_model_override(
                runtime_paths,
                thread_id="$thread",
                model_name=thread_model_name,
                entity_names=("leader", "worker"),
                config=config,
            )
        execution_identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="leader",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id="$thread",
            resolved_thread_id="$thread",
            session_id="session-1",
        )
        tools = DelegateTools(
            agent_name="leader",
            runtime_paths=runtime_paths,
            config=config,
            workspace_root=agent_workspace_root_path(runtime_paths.storage_root, "leader"),
            execution_identity=execution_identity,
            delegation_depth=0,
            delegation_executor=default_delegation_executor(),
        )
        runtime_context = make_test_tool_runtime_context(
            agent_name="leader",
            target=MessageTarget(
                room_id="!room:example.org",
                source_thread_id="$thread",
                resolved_thread_id="$thread",
                reply_to_event_id=None,
                session_id="session-1",
            ),
            requester_id="@alice:example.org",
            client=MagicMock(),
            config=config,
            runtime_paths=runtime_paths,
            relations=make_relation_lookup(),
            conversation_reader=make_conversation_reader_mock(),
            active_model_name="default",
        )

        async def fake_ai_response(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
            context = get_tool_runtime_context()
            assert context is not None
            assert context.agent_name == "worker"
            assert context.room_id == "!room:example.org"
            assert context.active_model_name == expected_model_name
            assert ctx.room_id == "!room:example.org"
            assert ctx.thread_id == "$thread"
            assert ctx.active_model_name == expected_model_name
            return TurnResult("done")

        with (
            tool_runtime_context(runtime_context),
            patch("mindroom.ai.ai_response", new=AsyncMock(side_effect=fake_ai_response)),
        ):
            result = await tools.run_subagent(agent_name="worker", task="do work", model=model)

        _assert_unretained_result_with_receipt(result, "done")


class TestDelegateToolRegistration:
    """Test that the delegate tool is properly registered in the metadata registry."""

    def test_delegate_in_tool_metadata(self) -> None:
        """Test that delegate tool appears in the metadata registry."""
        assert "delegate" in builtin_tool_registry()
        meta = builtin_tool_registry().entries["delegate"]
        assert meta.display_name == "Subagents"
        assert meta.status.value == "available"
        assert meta.setup_type.value == "none"
        assert meta.category.value == "productivity"


class TestDelegateConfigValidation:
    """Test config validation for delegate_to field."""

    def test_valid_delegate_to(self) -> None:
        """Test that valid delegate_to targets are accepted."""
        config = _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["worker"],
                ),
                "worker": AgentConfig(display_name="Worker", role="Work"),
            },
        )
        assert config.agents["leader"].delegate_to == ["worker"]

    def test_delegate_to_unknown_agent(self) -> None:
        """Test that referencing an unknown agent in delegate_to raises ValueError."""
        with pytest.raises(ValueError, match="delegates to unknown agent 'nonexistent'"):
            _make_config(
                {
                    "leader": AgentConfig(
                        display_name="Leader",
                        role="Lead",
                        delegate_to=["nonexistent"],
                    ),
                },
            )

    def test_delegate_to_self(self) -> None:
        """Test that an agent may explicitly allow delegation to itself."""
        config = _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["leader"],
                ),
            },
        )

        assert config.agents["leader"].delegate_to == ["leader"]

    def test_empty_delegate_to(self) -> None:
        """Test that empty delegate_to is the default."""
        config = _make_config(
            {
                "agent": AgentConfig(display_name="Agent", role="Do things"),
            },
        )
        assert config.agents["agent"].delegate_to == []


class TestDelegateAutoInjection:
    """Test that DelegateTools is auto-injected when delegate_to is configured."""

    def test_auto_inject_delegate_tool(self, tmp_path: Path) -> None:
        """Agent with delegate_to should automatically get the delegate tool."""
        config = _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["worker"],
                ),
                "worker": AgentConfig(display_name="Worker", role="Work"),
            },
        )
        config = _bind_runtime_paths(config, tmp_path)
        build = create_agent(
            "leader",
            config=config,
            runtime_paths=runtime_paths_for(config),
            execution_identity=None,
            include_interactive_questions=False,
            knowledge=None,
            model=turn_model(config, runtime_paths_for(config), "leader"),
            plugins=config_plugins(config, runtime_paths_for(config)),
        )
        tool_names = [toolkit.name for toolkit in build.spec.toolkits]
        assert "delegate" in tool_names

    def test_no_delegate_tool_without_config(self, tmp_path: Path) -> None:
        """Agent without delegate_to should not get the delegate tool."""
        config = _make_config(
            {
                "worker": AgentConfig(display_name="Worker", role="Work"),
            },
        )
        config = _bind_runtime_paths(config, tmp_path)
        build = create_agent(
            "worker",
            config=config,
            runtime_paths=runtime_paths_for(config),
            execution_identity=None,
            include_interactive_questions=False,
            knowledge=None,
            model=turn_model(config, runtime_paths_for(config), "worker"),
            plugins=config_plugins(config, runtime_paths_for(config)),
        )
        tool_names = [toolkit.name for toolkit in build.spec.toolkits]
        assert "delegate" not in tool_names

    def test_depth_limit_prevents_injection(self, tmp_path: Path) -> None:
        """At max depth, delegate tool should not be auto-injected."""
        config = _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["worker"],
                ),
                "worker": AgentConfig(display_name="Worker", role="Work"),
            },
        )
        config = _bind_runtime_paths(config, tmp_path)
        build = create_agent(
            "leader",
            config=config,
            runtime_paths=runtime_paths_for(config),
            execution_identity=None,
            include_interactive_questions=False,
            delegation_depth=MAX_DELEGATION_DEPTH,
            knowledge=None,
            model=turn_model(config, runtime_paths_for(config), "leader"),
            plugins=config_plugins(config, runtime_paths_for(config)),
        )
        tool_names = [toolkit.name for toolkit in build.spec.toolkits]
        assert "delegate" not in tool_names

    def test_explicit_delegate_skipped_when_delegate_to_empty(self, tmp_path: Path) -> None:
        """Explicit 'delegate' in tools list should be skipped when delegate_to is empty."""
        config = _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    tools=["delegate"],
                ),
            },
        )
        config = _bind_runtime_paths(config, tmp_path)
        build = create_agent(
            "leader",
            config=config,
            runtime_paths=runtime_paths_for(config),
            execution_identity=None,
            include_interactive_questions=False,
            knowledge=None,
            model=turn_model(config, runtime_paths_for(config), "leader"),
            plugins=config_plugins(config, runtime_paths_for(config)),
        )
        tool_names = [toolkit.name for toolkit in build.spec.toolkits]
        assert "delegate" not in tool_names

    def test_depth_limit_prevents_explicit_delegate_tool(self, tmp_path: Path) -> None:
        """At max depth, explicit 'delegate' in tools list should be skipped."""
        config = _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    tools=["delegate"],
                    delegate_to=["worker"],
                ),
                "worker": AgentConfig(display_name="Worker", role="Work"),
            },
        )
        config = _bind_runtime_paths(config, tmp_path)
        build = create_agent(
            "leader",
            config=config,
            runtime_paths=runtime_paths_for(config),
            execution_identity=None,
            include_interactive_questions=False,
            delegation_depth=MAX_DELEGATION_DEPTH,
            knowledge=None,
            model=turn_model(config, runtime_paths_for(config), "leader"),
            plugins=config_plugins(config, runtime_paths_for(config)),
        )
        tool_names = [toolkit.name for toolkit in build.spec.toolkits]
        assert "delegate" not in tool_names

    def test_depth_limit_prevents_default_tools_delegate(self, tmp_path: Path) -> None:
        """At max depth, 'delegate' from defaults.tools should be skipped."""
        config = Config(
            agents={
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead",
                    delegate_to=["worker"],
                ),
                "worker": AgentConfig(display_name="Worker", role="Work"),
            },
            models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
            defaults=DefaultsConfig(tools=["delegate"]),
        )
        config = _bind_runtime_paths(config, tmp_path)
        build = create_agent(
            "leader",
            config=config,
            runtime_paths=runtime_paths_for(config),
            execution_identity=None,
            include_interactive_questions=False,
            delegation_depth=MAX_DELEGATION_DEPTH,
            knowledge=None,
            model=turn_model(config, runtime_paths_for(config), "leader"),
            plugins=config_plugins(config, runtime_paths_for(config)),
        )
        tool_names = [toolkit.name for toolkit in build.spec.toolkits]
        assert "delegate" not in tool_names


class TestDescribeAgentDelegation:
    """Test that describe_agent includes delegation info."""

    def test_describe_agent_with_delegation(self) -> None:
        """Test that describe_agent output includes delegation targets."""
        config = _make_config(
            {
                "leader": AgentConfig(
                    display_name="Leader",
                    role="Lead the team",
                    delegate_to=["code", "research"],
                ),
                "code": AgentConfig(display_name="CodeAgent", role="Code"),
                "research": AgentConfig(display_name="ResearchAgent", role="Research"),
            },
        )
        description = describe_agent("leader", config, builtin_tool_registry())
        assert "Can delegate to: code, research" in description

    def test_describe_agent_without_delegation(self) -> None:
        """Test that describe_agent output omits delegation when not configured."""
        config = _make_config(
            {
                "worker": AgentConfig(display_name="Worker", role="Do work"),
            },
        )
        description = describe_agent("worker", config, builtin_tool_registry())
        assert "delegate" not in description.lower()
