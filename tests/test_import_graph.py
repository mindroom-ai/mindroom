"""Import-graph regression tests for slim entry points (#1436).

Two guards keep import-time regressions from creeping back:

1. A heavy-optional-dependency ban: importing the primary runtime must not
   import provider SDKs, storage engines, or ML/data stacks; those load on
   first use.
   Slim entry points additionally must not import the nio matrix client or the
   mcp SDK, which the primary runtime genuinely needs at boot.
2. A third-party allowlist: each slim entry point may only load the
   third-party packages it loads today. Any new package in the graph fails
   loudly — either defer the import (see the AGENTS.md import rule) or extend
   the allowlist as a conscious, reviewed decision. The orchestrator uses the
   narrower heavy-optional-dependency ban because its core boot graph is large.

Each probe runs in a subprocess so the assertion sees exactly what the import
graph pulls in.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_PROVIDER_SDK_ROOTS = (
    "anthropic",
    "boto3",
    "google.genai",
    "groq",
    "ollama",
    "openai",
)
_HEAVY_OPTIONAL_RUNTIME_ROOTS = (
    # Provider-specific clients and authentication.
    *_PROVIDER_SDK_ROOTS,
    "google.auth",
    "google.oauth2",
    # Storage engines.
    "chromadb",
    "graphiti_core",
    "mem0",
    "relate",
    # ML and data stacks.
    "numpy",
    "pandas",
    "scipy",
    "sentence_transformers",
    "sklearn",
    "torch",
    "transformers",
)
_SLIM_ONLY_ROOTS = ("mcp", "nio")
# A schema-only consumer must not load the collaborators used to validate a running config.
_CONFIG_RUNTIME_ROOTS = (
    "mindroom.config.runtime",
    "mindroom.delegation.personas",
    "mindroom.providers.registry",
    "mindroom.tool_system.agent_tools",
    "mindroom.tool_system.plugin_imports",
    "mindroom.tool_system.plugins",
    "mindroom.tool_system.registry",
    "mindroom.tool_system.settings",
)

# Small, stable third-party footprints shared by the config layer and the
# registry chain: pydantic and yaml for config, structlog/rich for logging,
# cryptography for credentials, dotenv for runtime env files.
_CONFIG_LAYER_ROOTS = frozenset(
    {
        "annotated_types",
        "attr",
        "colorama",
        "cryptography",
        "cython_runtime",
        "dotenv",
        "greenlet",
        "pydantic",
        "pydantic_core",
        "pygments",
        "rich",
        "structlog",
        "typing_extensions",
        "typing_inspection",
        "yaml",
    },
)
# The registry additionally carries httpx (sandbox proxy transport) and click
# (tool CLI plumbing).
_REGISTRY_ROOTS = _CONFIG_LAYER_ROOTS | frozenset({"brotli", "click", "httpx", "idna", "zstandard"})
# The httpx transport tree, which the tool-module sweep and the plugin API both load.
_HTTPX_TRANSPORT_ROOTS = frozenset(
    {
        "anyio",
        "attrs",
        "certifi",
        "h11",
        "h2",
        "hpack",
        "httpcore",
        "hyperframe",
        "outcome",
        "sniffio",
        "sortedcontainers",
        "trio",
    },
)
# The full tool-module sweep adds the docstring parser tool schemas read, packaging, and the httpx transport tree.
_TOOLS_ROOTS = _REGISTRY_ROOTS | _HTTPX_TRANSPORT_ROOTS | frozenset({"docstring_parser", "packaging"})
# Top-level CLI help only needs command metadata and presentation libraries.
# Command implementations must defer networking, crypto, config validation,
# and provider imports until the selected command runs.
_CLI_ROOTS = frozenset(
    {
        "annotated_doc",
        "attr",
        "click",
        "dotenv",
        "pygments",
        "rich",
        "shellingham",
        "typer",
    },
)
_ALLOWED_THIRD_PARTY_ROOTS: dict[str, frozenset[str]] = {
    "mindroom.desktop.protocol": frozenset({"dotenv"}),
    "mindroom.egress_broker.env": frozenset({"dotenv"}),
    "mindroom.matrix.runtime_media": frozenset({"dotenv"}),
    "mindroom.matrix.provisioning_env": frozenset({"dotenv"}),
    "mindroom.cli.main": _CLI_ROOTS,
    # Doctor may use the CLI, config, and HTTP stacks at import time, but no
    # provider, storage, or other feature-specific dependency.
    "mindroom.cli.doctor": _CLI_ROOTS | _REGISTRY_ROOTS,
    "mindroom.config.main": _CONFIG_LAYER_ROOTS,
    "mindroom.slack.integration": _CONFIG_LAYER_ROOTS,
    "mindroom.providers.credentials": _CONFIG_LAYER_ROOTS,
    "mindroom.tool_system.declarations": frozenset({"dotenv"}),
    # The tool values keep their import footprint minimal; toolkits.py adapts authoring toolkits into them.
    "mindroom.tool_system.tool_function": frozenset({"dotenv"}),
    "mindroom.tool_system.authoring": frozenset({"dotenv"}),
    # The owned schema generator reads annotations and docstrings and coerces arguments with pydantic.
    "mindroom.tool_system.tool_schema": frozenset(
        {"docstring_parser", "dotenv", "pydantic", "pydantic_core", "typing_extensions", "typing_inspection"},
    ),
    "mindroom.tool_system.placement": frozenset(
        {"annotated_types", "dotenv", "pydantic", "pydantic_core", "typing_extensions", "typing_inspection"},
    ),
    "mindroom.tool_system.settings": _CONFIG_LAYER_ROOTS,
    # The sandbox proxy client checks certifi's CA bundle for changes; certifi itself is only a path lookup.
    "mindroom.tool_system.metadata": _REGISTRY_ROOTS | frozenset({"certifi"}),
    "mindroom.tool_system.registration": _CONFIG_LAYER_ROOTS,
    # Plugins import their entry points without Agno: the registry footprint plus the OAuth helpers' clients
    # (authlib, requests, and the httpx transport tree), toolkit schema generation (docstring_parser),
    # and the provider registry's httpx2 client and tiktoken.
    "mindroom.plugin_api": _REGISTRY_ROOTS
    | _HTTPX_TRANSPORT_ROOTS
    | frozenset(
        {
            "authlib",
            "backports",  # HTTPX2/urllib3 can activate the zstd codec on Python 3.13.
            "chardet",
            "charset_normalizer",
            "docstring_parser",
            "httpx2",
            "requests",
            "socks",
            "tiktoken",
            "tiktoken_ext",
            "urllib3",
        },
    ),
    "mindroom.tools": _TOOLS_ROOTS,
    # The sandbox runner is the API server for worker tool execution: fastapi
    # and its dependency tree on top of the full registry footprint.
    "mindroom.api.sandbox_runner": _TOOLS_ROOTS
    | frozenset(
        {
            "annotated_doc",
            "authlib",
            "email_validator",
            "fastapi",
            "opentelemetry",  # A direct FastAPI dependency in 0.165.2.
            "orjson",
            "pydantic_extra_types",
            "python_multipart",
            "starlette",
        },
    ),
}

_BAN_PROBE_TEMPLATE = """
import importlib, json, sys

importlib.import_module({module!r})
roots = {roots!r}
loaded = sorted(
    name
    for name in sys.modules
    if any(name == root or name.startswith(root + ".") for root in roots)
)
print(json.dumps(loaded))
"""

_SLIM_PROBE_TEMPLATE = """
import importlib, json, sys

stdlib = set(sys.stdlib_module_names)
baseline = {{name.split(".")[0] for name in sys.modules}}
importlib.import_module({module!r})
{build_config}
banned_roots = {banned_roots!r}
banned = sorted(
    name
    for name in sys.modules
    if any(name == root or name.startswith(root + ".") for root in banned_roots)
)
# mypyc-compiled dependencies register hash-named helper modules (e.g.
# "4ef79d...__mypyc") that vary per build, so they are excluded from the
# footprint along with private roots and mindroom itself.
third_party = sorted(
    root
    for root in {{name.split(".")[0] for name in sys.modules}} - stdlib - baseline
    if not root.startswith("_") and not root.endswith("__mypyc") and not root.startswith("mindroom")
)
print(json.dumps({{"banned": banned, "third_party": third_party}}))
"""


def _run_script(probe: str, *, cwd: Path | None = None) -> str:
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _run_probe(probe: str) -> list[str]:
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return json.loads(result.stdout)


def _run_slim_probe(module: str) -> tuple[list[str], frozenset[str]]:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _SLIM_PROBE_TEMPLATE.format(
                module=module,
                # Building a config runs every integration's validation hook, so its footprint is measured after one.
                build_config="importlib.import_module('mindroom.config.main').Config(agents={})"
                if module == "mindroom.config.main"
                else "",
                banned_roots=(
                    _PROVIDER_SDK_ROOTS
                    + _SLIM_ONLY_ROOTS
                    + (_CONFIG_RUNTIME_ROOTS if module == "mindroom.config.main" else ())
                ),
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    payload = json.loads(result.stdout)
    return payload["banned"], frozenset(payload["third_party"])


def _assert_probe_clean(module: str, roots: tuple[str, ...]) -> None:
    loaded = _run_probe(_BAN_PROBE_TEMPLATE.format(module=module, roots=roots))
    assert loaded == [], f"importing {module} pulled in banned modules: {loaded}"


@pytest.mark.parametrize("module", sorted(_ALLOWED_THIRD_PARTY_ROOTS))
def test_slim_entry_point_import_contract(module: str) -> None:
    """One isolated import must satisfy both the banned-module and third-party contracts."""
    banned, third_party = _run_slim_probe(module)
    assert banned == [], f"importing {module} pulled in banned modules: {banned}"
    unexpected = sorted(third_party - _ALLOWED_THIRD_PARTY_ROOTS[module])
    assert not unexpected, (
        f"importing {module} now loads third-party packages not in its allowlist: {unexpected}. "
        "Defer the import to first use (see the AGENTS.md function-level import rule), "
        "or extend the allowlist here if the dependency is genuinely needed at import time."
    )


def test_bare_loop_resumes_sync_tool_without_matrix() -> None:
    """Neither loading the bare driver nor running a confirmed tool needs the host or Matrix delivery."""
    probe = """
import asyncio
import sys
import threading
from dataclasses import replace

blocked_imports = []

class BlockHost:
    def find_spec(self, fullname, path, target=None):
        if fullname in (
            "mindroom.config",
            "mindroom.credentials",
            "mindroom.event_journal",
            "mindroom.matrix",
            "mindroom.oauth",
            "mindroom.workers",
            "nio",
        ):
            blocked_imports.append(fullname)
            raise AssertionError(f"Unexpected import: {fullname}")

sys.meta_path.insert(0, BlockHost())
from mindroom.agent_loop.run import resume_agent, run_agent
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, NO_HOOKS
from mindroom.history.request_messages import build_resume_request
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunStatus
from mindroom.tool_system.context_scope import current_tool_call, get_tool_runtime_context
from tests.agent_loop.helpers import collect, context, gated, spec
from tests.fakes.scripted_model import ScriptedModel, answer, calls as request_tools, tool_call

original_arguments = {"text": "hello"}

class Approval:
    tool_call_id = "c1"
    tool_name = "echo"
    human_approval_required = True
    approved_worker_digest = None

    def binds_arguments(self, arguments):
        return arguments == original_arguments

async def main():
    calls = []
    loop_thread = threading.get_ident()
    tool_thread = None

    def echo(text: str) -> str:
        nonlocal tool_thread
        tool_thread = threading.get_ident()
        calls.append({"text": text})
        assert current_tool_call().context.model_name == "configured", "Wrong active model in echo"
        assert get_tool_runtime_context() is None, "Unexpected ambient runtime in echo"
        return text.upper()

    model = ScriptedModel([request_tools(tool_call("echo", "c1", **original_arguments)), answer("Done.")])
    agent = spec(model, gated(echo))
    ctx = replace(context(), model_name="configured")
    prompt = [Message(role="user", content="Echo hello.")]
    _, paused = await collect(run_agent(agent, prompt, ctx=ctx, persist=None, request_template=EMPTY_REQUEST))
    assert paused.status is RunStatus.paused
    assert paused.requirements[0].needs_confirmation
    assert calls == []

    _, finished = await collect(resume_agent(
        agent, paused, build_resume_request(paused=paused.messages, summary=None, history=[]),
        approved=(Approval(),),
        denied={}, context=lambda _: ctx,
        hooks=NO_HOOKS, persist=None, request_template=EMPTY_REQUEST,
    ))
    assert blocked_imports == [], f"Unexpected imports: {blocked_imports!r}"
    result = model.requests[-1].messages[-1]
    tool_result = (result.role, result.tool_call_id, result.content)
    assert tool_result == ("tool", "c1", "HELLO"), f"Unexpected tool result: {tool_result!r}"
    assert calls == [original_arguments]
    assert tool_thread != loop_thread
    assert finished.status is RunStatus.completed
    assert finished.content == "Done."

asyncio.run(main())
"""
    _run_script(probe, cwd=Path(__file__).resolve().parents[1])


@pytest.mark.parametrize("module", ["mindroom.providers.openai.chat", "mindroom.providers.anthropic.messages"])
def test_chat_adapters_import_without_hooks_or_matrix(module: str) -> None:
    """Recognizing transient context for prompt caching needs neither hooks nor Matrix."""
    probe = f"""
import importlib, sys

sys.modules["mindroom.hooks"] = None
sys.modules["mindroom.matrix"] = None
importlib.import_module({module!r})
"""
    _run_script(probe)


def test_plugin_api_defers_memory_storage_and_embedder_construction() -> None:
    """Importing public contracts must not load memory storage or the embedder factory."""
    _assert_probe_clean(
        "mindroom.plugin_api",
        (
            "mindroom.memory.file_backend",
            "mindroom.memory._vector_backend",
            "mindroom.memory.vector_store",
            "mindroom.memory._backend",
            "mindroom.embeddings.factory",
        ),
    )


def test_participation_state_has_no_framework_dependencies() -> None:
    """Using turn participation state must not load execution or provider integration."""
    _assert_probe_clean(
        "mindroom.participation.gate",
        ("agno", "mindroom.providers.tool_policy", "mindroom.hooks"),
    )


@pytest.mark.parametrize(
    ("statement", "extra_blocked"),
    [
        ("import mindroom.headless_runtime.approvals", ()),
        ("from mindroom.approval import policy", ("mindroom.matrix", "mindroom.config.main", "mindroom.constants")),
    ],
)
def test_approval_imports_without_matrix_delivery(statement: str, extra_blocked: tuple[str, ...]) -> None:
    """Inline approval needs no card manager; matching rules needs no application config or runtime paths either."""
    probe = f"""
import sys

class BlockDelivery:
    def find_spec(self, fullname, path, target=None):
        if fullname in ("mindroom.approval.manager", "nio", *{extra_blocked!r}):
            raise AssertionError(f"Unexpected import: {{fullname}}")

sys.meta_path.insert(0, BlockDelivery())
{statement}
"""
    _run_script(probe)


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("mindroom.workflow_constants", ("mindroom.constants",)),
        ("mindroom.run_metadata_keys", ("mindroom.constants",)),
        ("mindroom.matrix_content_keys", ("mindroom.constants",)),
        (
            "mindroom.constants",
            ("mindroom.workflow_runs", "mindroom.run_metadata_keys", "mindroom.matrix"),
        ),
    ],
)
def test_feature_keys_and_shared_constants_import_independently(module: str, forbidden: tuple[str, ...]) -> None:
    """Importing one side of the split must not pull in the other as a runtime dependency."""
    _assert_probe_clean(module, forbidden)


_WINDOWS_DESKTOP_PROBE = """
import json, sys, types

# The MCP SDK gates its POSIX-only imports on sys.platform, which this probe keeps at the host's value.
import mcp

for name in ("fcntl", "pwd", "termios"):
    sys.modules[name] = None

# The lock module picks its implementation from the platform. Everything else keeps this
# host's platform and has no msvcrt, because the standard library and third-party packages
# take Windows-only branches when either is present.
import asyncio, mindroom
msvcrt = types.ModuleType("msvcrt")
msvcrt.LK_UNLCK, msvcrt.LK_LOCK, msvcrt.LK_NBLCK = 0, 1, 2
msvcrt.locking = lambda fd, mode, nbytes: None
sys.modules["msvcrt"] = msvcrt
host_platform, sys.platform = sys.platform, "win32"
import mindroom.file_locks
sys.platform = host_platform
del sys.modules["msvcrt"]

from typer.testing import CliRunner
from mindroom.cli.main import app

help_exit_codes = {{" ".join(command): CliRunner().invoke(app, [*command, "--help"]).exit_code for command in {commands!r}}}
for module in {modules!r}:
    __import__(module)
print(json.dumps({{"help": help_exit_codes, "posix_only": sorted(set({posix_only!r}) & set(sys.modules))}}))
"""


def test_desktop_app_observation_imports_without_posix_only_modules() -> None:
    """Windows has no fcntl, pwd, or termios; CLI help and every module a screenshot-only Desktop run loads must work."""
    app_observation_modules = (
        "mindroom.cli.desktop",
        "mindroom.cli.config",
        "mindroom.desktop.native_entry",
        "mindroom.desktop.native_host",
        "mindroom.desktop.bridge_session",
        "mindroom.desktop.session",
        "mindroom.desktop.transport",
        "mindroom.desktop.startup_errors",
        "mindroom.desktop.cloudflare_access",
        "mindroom.desktop.sso",
        "mindroom.desktop.pairing_client",
        "mindroom.matrix.olm_to_device",
    )
    commands = ((), ("desktop",), ("desktop", "run"), ("desktop", "access"), ("desktop", "setup"))
    posix_only = ("mindroom.desktop.login_environment", "mindroom.desktop.shell_prompt")
    probe = _WINDOWS_DESKTOP_PROBE.format(commands=commands, modules=app_observation_modules, posix_only=posix_only)

    payload = json.loads(_run_script(probe))
    assert payload["help"] == {" ".join(command): 0 for command in commands}
    assert payload["posix_only"] == [], "screenshot-only Desktop loaded folder or shell modules"


def test_service_status_pairing_check_does_not_load_matrix_or_http_clients(tmp_path: Path) -> None:
    """The macOS app polls `mindroom service status` every few seconds, so its pairing check must stay env-only."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("MINDROOM_PROVISIONING_URL=https://mindroom.chat\n", encoding="utf-8")
    service_environment = {"MINDROOM_CONFIG_PATH": str(config_path), "MINDROOM_STORAGE_PATH": str(tmp_path / "data")}
    probe = (
        "import json, sys\n"
        "from mindroom.cli.service import _service_pairing_required\n"
        "from mindroom.services.manager import get_service_manager\n"
        "get_service_manager().get_service_environment()\n"
        f"required = _service_pairing_required({service_environment!r})\n"
        "loaded = sorted(n for n in sys.modules if n.split('.')[0] in {'nio', 'httpx'})\n"
        "print(json.dumps({'required': required, 'loaded': loaded}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    payload = json.loads(result.stdout)
    assert payload == {"required": True, "loaded": []}


def test_primary_runtime_defers_heavy_optional_dependencies() -> None:
    """The orchestrator import must leave provider, storage, and ML/data engines unloaded."""
    _assert_probe_clean("mindroom.orchestrator", _HEAVY_OPTIONAL_RUNTIME_ROOTS)


def test_api_app_defers_heavy_optional_dependencies() -> None:
    """The API app import must leave the same engines and the authlib OAuth clients unloaded."""
    _assert_probe_clean("mindroom.api.main", (*_HEAVY_OPTIONAL_RUNTIME_ROOTS, "authlib.integrations", "joserfc"))


def test_worker_retirement_is_a_standard_library_leaf() -> None:
    """The retirement boundary exposes its descriptor-bound operations without loading another MindRoom module."""
    probe = """
import importlib
import json
import sys

import mindroom.workers

baseline = set(sys.modules)
module = importlib.import_module("mindroom.workers.worker_retirement")
loaded = sorted(name for name in set(sys.modules) - baseline if name.startswith("mindroom"))
print(json.dumps({"exports": module.__all__, "loaded": loaded}))
"""
    assert json.loads(_run_script(probe)) == {
        "exports": [
            "open_worker_state_root",
            "read_worker_identity",
            "read_worker_identity_record",
            "remove_directory_tree_at",
            "require_worker_identity",
            "worker_state_directories",
        ],
        "loaded": ["mindroom.workers.worker_retirement"],
    }


def test_custom_calculator_does_not_load_builtin_tools() -> None:
    """Importing a standalone toolkit must not register the built-in catalog."""
    _assert_probe_clean("mindroom.custom_tools.calculator", ("mindroom.tools",))


def test_builtin_tool_manifest_does_not_import_tool_metadata() -> None:
    """Built-in registration may write registry state without loading runtime metadata."""
    _assert_probe_clean(
        "mindroom.tools",
        ("mindroom.tool_system.metadata",),
    )


def test_atlassian_connection_plugins_do_not_load_the_toolkit() -> None:
    """Declaring extra Atlassian connections in a plugin must not load the HTTP client or its log filter."""
    _assert_probe_clean(
        "mindroom.tool_system.atlassian_connections",
        ("mindroom.custom_tools.atlassian", "mindroom.custom_tools.atlassian_client"),
    )


def test_tool_auto_install_smoke_entrypoint_imports() -> None:
    """The repository smoke entry point must use the post-split tool-system surfaces."""
    subprocess.run(
        [sys.executable, "-c", "import scripts.testing.tool_auto_install_smoke"],
        check=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        (
            "mindroom.delegation.sessions",
            (
                "mindroom.delegation.recovery",
                "mindroom.delegation.execution",
                "mindroom.delegation.lifecycle",
                "mindroom.custom_tools.delegate",
            ),
        ),
        (
            "mindroom.delegation.audit",
            (
                "mindroom.delegation.sessions",
                "mindroom.delegation.lifecycle",
                "mindroom.delegation.recovery",
                "mindroom.delegation.execution",
            ),
        ),
        ("mindroom.delegation.execution", ("mindroom.ai", "mindroom.custom_tools.delegate")),
        ("mindroom.delegation.state", ("agno", "mindroom.config", "mindroom.knowledge")),
    ],
)
def test_delegation_dependencies_point_toward_state_and_storage(module: str, forbidden: tuple[str, ...]) -> None:
    """Storage/audit cannot boot execution; the driver cannot construct its response adapter."""
    _assert_probe_clean(module, forbidden)


def test_tool_hooks_do_not_load_tool_job_runtime() -> None:
    """Authority hooks look up the current runtime without importing job execution."""
    _assert_probe_clean("mindroom.tool_system.tool_hooks", ("mindroom.tool_jobs.runtime",))


def test_shell_supervisor_stays_independent_of_tool_jobs_and_background_scope() -> None:
    """Supervisor startup must not load job runtime or turn background-scope modules."""
    _assert_probe_clean(
        "mindroom.shell.supervisor",
        ("mindroom.tool_jobs", "mindroom.shell.background_scope"),
    )
