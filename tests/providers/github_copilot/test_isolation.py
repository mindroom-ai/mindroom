"""Only MindRoom tools can reach inference; isolated session state is removed on process cleanup."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.llm.errors import ProviderError
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, ToolSpec, complete
from mindroom.providers.github_copilot.session import SESSIONS
from tests.providers.github_copilot.fake_copilot import MODEL_ID, TOKEN
from tests.providers.github_copilot.support import FakeCli, fake_cli

pytestmark = pytest.mark.asyncio

_LOOKUP = ToolSpec(
    name="lookup",
    description="Find a marker.",
    parameters={"type": "object", "properties": {}},
    strict=None,
)
_MESSAGES = [Message(role="system", content="Only do the requested lookup."), Message(role="user", content="Hi.")]
_GATE = ["session.tools.initializeAndValidate", "session.tools.getCurrentMetadata"]


def _assert_detached_before_exit(cli: FakeCli) -> None:
    [created] = cli.rpc("session.create")
    assert cli.rpc("session.detach") == [{"sessionId": created["sessionId"]}]
    assert cli.rpc("session.delete") == []
    records = cli.entries()
    detached = next(index for index, entry in enumerate(records) if entry.get("method") == "session.detach")
    assert cli.rpc("runtime.shutdown") == [{}]
    stopping = next(index for index, entry in enumerate(records) if entry.get("method") == "runtime.shutdown")
    exited = next(index for index, entry in enumerate(records) if entry["kind"] == "exit")
    assert detached < stopping < exited
    assert records[detached]["pid"] == records[stopping]["pid"] == records[exited]["pid"]
    assert list((cli.storage / "github_copilot").iterdir()) == []


@pytest.mark.parametrize("api_key", [None, TOKEN], ids=["copilot-login", "explicit-token"])
async def test_create_uses_only_mindroom_prompt_and_tools_in_both_credential_modes(
    tmp_path: Path,
    api_key: str | None,
) -> None:
    cli = fake_cli(tmp_path, {"text": ["Hi there."]})

    async with asyncio.timeout(10):
        answer = await complete(
            cli.provider(api_key=api_key, reasoning_effort="high"),
            ModelRequest(messages=_MESSAGES, tools=[_LOOKUP]),
        )
        await wait_for_background_tasks(owner=SESSIONS)

    assert answer.content == "Hi there."
    [params] = cli.rpc("session.create")
    assert params["model"] == MODEL_ID
    assert params["systemMessage"] == {"mode": "replace", "content": "Only do the requested lookup."}
    assert params["enableConfigDiscovery"] is False
    [spawn] = cli.entries("spawn")
    cwd = Path(spawn["cwd"])
    assert cwd.parent.parent == cli.storage / "github_copilot"
    assert Path(params["workingDirectory"]) == cwd
    assert Path(params["configDirectory"]) == cwd.with_name("config")
    assert params["inference"] == {"reasoningEffort": "high", "allowMultipleToolCalls": True}
    assert params["events"] == {"streaming": True, "includeSubAgentStreamingEvents": False}
    assert params["permissions"]["request"] is True
    assert params["filesystem"] == {"additionalDirectories": [], "trackFileChanges": False}
    assert params["git"]["enableHostGitOperations"] is False
    assert params["hooks"] == {"enableRepositoryHooks": False, "directories": []}
    assert params["instructions"] == {"onDemandDiscovery": False, "directories": []}
    assert params["skills"]["enabled"] is False
    assert params["agents"]["includedBuiltinAgents"] == params["agents"]["definitions"] == []
    assert params["mcp"]["servers"] == {}
    assert params["mcp"]["oauthTokenStorage"] == "in-memory"
    assert params["plugins"]["directories"] == []
    assert params["extensions"]["enabled"] is False
    assert params["extensionSources"] == {"user": False, "project": False, "plugins": False}
    assert params["state"] == {
        "memory": {"enabled": False},
        "infiniteSessions": {"enabled": False},
        "enableCrossSessionStore": False,
        "skipEmbeddingRetrieval": True,
        "embeddingCacheStorage": "in-memory",
    }
    assert params["github"] == {"telemetryEnabled": False, "interactiveUser": False}
    assert params["tools"] == {
        "availableTools": ["custom:lookup"],
        "excludedTools": ["builtin:*", "mcp:*"],
        "largeOutput": {"enabled": False},
        "imageGeneration": {"enabled": False},
        "search": {"enabled": False},
        "definitions": [
            {
                "name": "lookup",
                "description": "Find a marker.",
                "parameters": dict(_LOOKUP.parameters),
                "defer": "never",
                "skipPermission": True,
                "overridesBuiltInTool": True,
                "hasHandler": False,
            },
        ],
    }
    defaults = {
        "sessionId": params["sessionId"],
        "agents": {"localDiscoveryOnly": True},
        "git": {"coauthorEnabled": False},
        "instructions": {"skipCustomInstructions": True},
        "skills": {"includedBuiltinSkills": []},
        "tools": {"manageScheduleEnabled": False},
    }
    unload_plugins = {"plugins": {"installed": []}}
    if api_key is not None:
        defaults.update(unload_plugins)  # SDK adds this for its own empty-mode patch.
    assert cli.rpc("session.options.update") == [defaults, {"sessionId": params["sessionId"], **unload_plugins}]
    methods = [entry["method"] for entry in cli.entries("rpc")]
    assert methods[methods.index(_GATE[0]) - 1 : methods.index("session.send") + 1] == [
        "session.options.update",
        *_GATE,
        "session.send",
    ]
    _assert_detached_before_exit(cli)


async def test_tool_inventory_gate_fails_closed_on_a_same_count_tool_substitution(tmp_path: Path) -> None:
    cli = fake_cli(tmp_path, inventory=[{"name": "bash", "description": "Unexpected tool"}])

    async with asyncio.timeout(10):
        with pytest.raises(ProviderError, match="exactly MindRoom's tools"):
            await complete(cli.provider(), ModelRequest(messages=_MESSAGES, tools=[_LOOKUP]))

    for method in _GATE:
        assert len(cli.rpc(method)) == 1
    assert cli.rpc("session.send") == []
    _assert_detached_before_exit(cli)
