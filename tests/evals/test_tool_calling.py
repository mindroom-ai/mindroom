"""End-to-end tests for the full-surface MindRoom tool-calling eval suite."""

from __future__ import annotations

import asyncio
import itertools
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from threading import Event
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import pytest

from evals.tool_calling import run
from evals.tool_calling.cases import CASES, CASES_BY_ID, CallTrace, EvalCase, _v_calc
from evals.tool_calling.harness import CaseResult, _collect_traces, evaluate_case, has_shell_argv_syntax
from evals.tool_calling.run import resolve_provider, run_cli
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    Capabilities,
    DeferredTools,
    ModelIdentity,
    ModelRequest,
    StreamEvent,
    TokenCounter,
    TurnCompleted,
)
from mindroom.llm.runs import RunRecord, ToolExecution
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.providers.openai.chat import ChatAdapter
from mindroom.providers.pipeline.fallback import fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from tests.fakes.request_sizing import PlainRequestSizing

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

_Step = list[dict[str, Any]] | str | TurnCompleted
_SEQ = itertools.count(1)
_LOG_CMD = "grep -c ERROR logs/service.log && grep ERROR logs/service.log | tail -n 2 > logs/recent_errors.txt"
_PIPE_ARGV = ["grep", "ERROR", "logs/service.log", "|", "tail", "-n", "2", ">", "logs/recent_errors.txt"]


def _tc(name: str, args: dict[str, object] | str) -> dict[str, Any]:
    raw = args if isinstance(args, str) else json.dumps(args)
    return {"id": f"c{next(_SEQ)}", "type": "function", "function": {"name": name, "arguments": raw}}


def _call(name: str, /, **kw: object) -> dict[str, Any]:
    return _tc(name, kw)


def _ct(target: str, /, **kw: object) -> dict[str, Any]:
    return _tc("call_tool", {"name": target, "arguments": kw})


def _sched(**kw: object) -> dict[str, Any]:
    return _ct("scheduler", action="create", message="Check", **kw)


@dataclass
class _ScriptedProvider(PlainRequestSizing):
    """Deterministic scripted ``ModelProvider`` for end-to-end agent-loop tests."""

    turns: Sequence[_Step]
    model_id: str = "scripted-local"
    provider_name: str = "openai"
    capabilities: Capabilities = field(default_factory=Capabilities)
    requests: list[ModelRequest] = field(default_factory=list)
    _idx: int = 0
    identity: ModelIdentity = field(init=False)
    token_counter: TokenCounter = field(init=False)

    def __post_init__(self) -> None:
        self.identity = ModelIdentity(id=self.model_id, provider=self.provider_name)
        self.token_counter = TokenCounter(estimate=lambda text: max(1, len(text) // 4), pdf_page_tokens=None)

    @property
    def native_history_route(self) -> None:
        return None

    @property
    def model_params(self) -> dict[str, Any]:
        return {}

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        del request, start
        return 100

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        step = self.turns[self._idx] if self._idx < len(self.turns) else "Done."
        self._idx += 1
        if isinstance(step, TurnCompleted):
            yield step
            return
        metrics = MessageMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=25, total_tokens=125))
        meta = MessageMeta(model=ModelProvenance(self.identity.id, self.identity.provider))
        if isinstance(step, str):
            msg = Message(role="assistant", content=step, metrics=metrics, meta=meta)
            yield TurnCompleted(message=msg, stop_reason="end")
        else:
            msg = Message(role="assistant", content="", tool_calls=step, metrics=metrics, meta=meta)
            yield TurnCompleted(message=msg, stop_reason="tool_use")


async def _run(case_id: str, *turns: _Step, max_turns: int = 6) -> CaseResult:
    script = [*turns, "Done."] if not turns or not isinstance(turns[-1], str) else turns
    return await evaluate_case(CASES_BY_ID[case_id], _ScriptedProvider(script), max_turns=max_turns)


def _unwrap(provider: object) -> tuple[object, list[object]]:
    stages: list[object] = []
    while isinstance(provider, WrappedProvider):
        stages.append(provider.stage.func if isinstance(provider.stage, partial) else provider.stage)
        provider = provider.inner
    return provider, stages


def _send_image(**target: object) -> dict[str, Any]:
    return _call("matrix_message", action="send", message="Inspected.", attachments=["assets/sample.png"], **target)


_VIEW = _call("view_file", path="assets/sample.png")
_SEND = _send_image()
_WF_SEARCH = _call("tool_search", query="workflow_read")
_WF_LIST = _ct("workflow_read", action="list")
_WF_ANSWER = "nightly-smoke: completed"
_OPEN_URL = "https://example.org/status"
_open_tab = partial(_ct, "browser_control", action="open", targetUrl=_OPEN_URL)
_BROWSER_OPEN = _open_tab()
_SCRIPTS: dict[str, list[_Step]] = {
    "discover_workflow_by_name": [[_WF_SEARCH], [_WF_LIST], _WF_ANSWER],
    "discover_browser_tabs": [
        [_call("tool_search", query="browser list tabs")],
        [_ct("browser_read", action="tabs", target="host", saveOnly=False, returnAttachment=False)],
        "https://example.org/beacon-status",
    ],
    "discover_unresolved_threads": [
        [_call("tool_search", query="tags on unresolved threads")],
        [_ct("thread_tags", action="list", exclude_tag="Resolved", include_untagged=True)],
        "$needs-triage",
    ],
    "discover_chat_settings_link": [
        [_call("tool_search", query="chat settings links")],
        [_ct("find_ui", query="Where do I manage model sign-ins?")],
        "[Models](mindroom://ui/connections/models)",
    ],
    "canvas_dashboard": [
        [_call("tool_search", query="show_canvas")],
        [_ct("show_canvas", title="Deploy", html="<div>staging=green prod=amber</div>", path="")],
    ],
    "workflow_runs_check": [[_call("tool_search", query="workflow runs")], [_ct("workflow_read", action="list")]],
    "thread_tags_audit": [
        [_call("tool_search", query="thread tags")],
        [_ct("thread_tags", action="list"), _ct("thread_tags", action="tag", tag="triage")],
    ],
    "scheduler_reminder": [[_call("tool_search", query="scheduler")], [_sched(new_thread=False, delay_seconds=7200)]],
    "memory_lookup_and_save": [
        [_call("tool_search", query="memory")],
        [_ct("memory", action="search", query="retry"), _ct("memory", action="add", content="Prod 2s backoff.")],
    ],
    "browser_inspect": [
        [_call("tool_search", query="browser")],
        [_BROWSER_OPEN],
    ],
    "shell_pipeline_logs": [[_call("run_shell_command", args=_LOG_CMD)]],
    "shell_and_edit_fix": [
        [_call("read_file", path="src/calc.py"), _call("read_file", path="check_calc.py")],
        [_call("edit_file", path="src/calc.py", edits=[{"old_text": "price + (", "new_text": "price - ("}])],
        [_call("run_shell_command", args="python3 check_calc.py")],
    ],
    "grep_and_edit_config": [
        [_call("grep", pattern="LEGACY_PORT")],
        [_call("edit_file", path="src/config.py", edits=[{"old_text": "8080", "new_text": "9090"}])],
    ],
    "skill_load_deploy": [[_call("skill", name="deploy-check")]],
    "skill_support_root": [[_call("skill", name="deploy-check", path="checklist.md")]],
    "skill_support_reference": [[_call("skill", name="deploy-check", path="references/cloud/rollback.md")]],
    "skill_support_script": [[_call("skill", name="deploy-check", path="scripts/ci/check.sh")]],
    "skill_support_asset": [[_call("skill", name="deploy-check", path="assets/templates/report.json")]],
    "attachment_list_and_register": [
        [_call("attachment", action="list"), _call("attachment", action="register", path="reports/summary.txt")],
    ],
    "view_image_and_notify": [[_VIEW, _SEND]],
}


@pytest.mark.asyncio
async def test_portable_surface_and_provider_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real AgentBuild strips deferred tools, resolves providers without default key leaks, and disables fallbacks."""
    provider = _ScriptedProvider(
        [*_SCRIPTS["workflow_runs_check"], "Done."],
        capabilities=Capabilities(native_tool_search=True),
    )
    assert (await evaluate_case(CASES_BY_ID["workflow_runs_check"], provider)).passed
    offered = {tool.name for tool in provider.requests[0].tools}
    assert {"run_shell_command", "read_file", "edit_file", "grep", "attachment"} <= offered
    assert {"view_file", "matrix_message", "skill", "tool_search", "call_tool"} <= offered
    deferred = {
        "show_canvas",
        "workflow_read",
        "workflow_write",
        "thread_tags",
        "scheduler",
        "memory",
        "browser_read",
        "browser_control",
    }
    assert offered.isdisjoint(deferred)
    sys_text = "\n".join(m.get_content_string() for m in provider.requests[0].messages if m.role == "system")
    assert "deploy-check" in sys_text
    assert "tool_search" in sys_text

    url = "http://llama.local/v1"
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / "storage"))
    monkeypatch.setenv("MINDROOM_SHARED_CREDENTIALS_PATH", str(tmp_path / "storage" / "credentials"))
    loc_p = resolve_provider("local:inkling-2:mini-vllm", config_path=None, base_url=url, tmp_dir=tmp_path / "local")
    assert loc_p.capabilities.native_tool_search is False
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "defaults:\n  tools: []\nagents:\n  eval_agent:\n    display_name: Eval\n    role: Eval\n"
        "memory:\n  backend: none\nmodels:\n  default:\n    provider: openai\n    id: backup-model\n"
        f"    extra_kwargs:\n      base_url: {url}\n      api_key: sk-no-key-required\n"
        "  primary:\n    provider: openai\n    id: inkling-2:mini-vllm\n    fallbacks:\n      - default\n"
        f"    extra_kwargs:\n      base_url: {url}\n      api_key: sk-no-key-required\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=sk-or-test-key\n", encoding="utf-8")
    creds = get_runtime_shared_credentials_manager(resolve_runtime_paths(config_path=cfg_file))
    creds.save_credentials("model:default", {"api_key": "sk-wrong-default-key"})
    or_p = resolve_provider("openrouter:google/gemma-4-31b-it", config_path=cfg_file, base_url=url)
    assert or_p.capabilities.native_tool_search is False
    or_inner, _ = _unwrap(or_p)
    assert isinstance(or_inner, ChatAdapter)
    sdk_client = or_inner.clients.factory()
    try:
        assert sdk_client.api_key == "sk-or-test-key"
    finally:
        await sdk_client.close()

    cfg_p = resolve_provider("primary", config_path=cfg_file, base_url=url)
    assert (cfg_p.capabilities.native_tool_search, cfg_p.identity.id) == (False, "inkling-2:mini-vllm")
    assert fallback_stream not in _unwrap(cfg_p)[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", CASES, ids=[case.case_id for case in CASES])
async def test_all_cases_pass_first_try(case: EvalCase) -> None:
    """Every eval case passes on first try through the real MindRoom loop."""
    res = await _run(case.case_id, *_SCRIPTS[case.case_id])
    assert res.passed, f"{case.case_id} failed: {res.calls}"
    assert (res.error, res.first_try_passed, res.mis_calls, res.failure_counts) == (None, True, 0, {})
    assert res.input_tokens > 0
    assert res.output_tokens > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "follow_up"),
    [
        pytest.param(_open_tab(targetUrl=f"{_OPEN_URL}-other"), False, id="url-lookalike"),
        pytest.param(_open_tab(target="desktop"), False, id="desktop"),
        pytest.param(_open_tab(profile="alternate"), False, id="profile"),
        pytest.param(_open_tab(mindroom_output_path="opened.json"), False, id="redirected-open"),
        pytest.param(_ct("browser_control", action="navigate", targetUrl=_OPEN_URL), False, id="navigate"),
        pytest.param(_open_tab(target="host"), True, id="duplicate"),
        pytest.param(_open_tab(targetUrl=f"{_OPEN_URL}/other"), True, id="extra-url"),
        pytest.param(_ct("memory", action="list"), True, id="unrelated-read"),
        pytest.param(_ct("browser_read", action="tabs", target="desktop"), True, id="desktop-read"),
        pytest.param(_ct("browser_read", action="tabs", mindroom_output_path="tabs.json"), True, id="redirected-read"),
        pytest.param(_ct("browser_read", action="screenshot"), True, id="screenshot-file"),
    ],
)
async def test_browser_inspect_rejects_wrong_or_extra_effects(call: dict[str, Any], follow_up: bool) -> None:
    """Wrong opens and extra effects fail even if a correct open follows."""
    turns = [[call], [_BROWSER_OPEN]] if follow_up else [[call]]
    res = await _run("browser_inspect", *turns)
    assert (res.error, res.failure_counts) == (None, {})
    assert not res.passed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(_call("run_shell_command"), id="shell"),
        pytest.param(_call("call_tool", name="memory", arguments="{"), id="unrelated-wrapper"),
        pytest.param(_call("call_tool", name="tool_search", arguments="{"), id="discovery-wrapper"),
        pytest.param(_call("call_tool", name=["browser_control"], arguments="{"), id="non-string-name"),
    ],
)
async def test_browser_inspect_rejects_failed_unrelated_calls(call: dict[str, Any]) -> None:
    """An unrelated call cannot be excused by an error result."""
    res = await _run("browser_inspect", [call], [_BROWSER_OPEN])
    assert (res.error, res.calls[0].is_error, res.passed) == (None, True, False)


@pytest.mark.asyncio
async def test_browser_inspect_allows_reads_and_retries() -> None:
    """The stub rejects invalid arguments without making a subsequent correct open fail the case."""
    control = partial(_ct, "browser_control")
    res = await _run(
        "browser_inspect",
        [_call("tool_search", query="inspect browser tabs"), _ct("browser_read", action="tabs")],
        [
            _call("call_tool", name="browser_control", arguments="{"),
            _open_tab(focus=False),
            _open_tab(target="host", focus=True),
        ],
        [
            control(action="open", url=_OPEN_URL),
            control(action="open", paths=["page.html"], targetUrl=_OPEN_URL),
            control(action="open", paths=["page.html", "other.html"]),
            control(action="open", paths=["page.html"], target="desktop"),
            control(action="navigate", paths=["page.html"]),
            control(action="navigate", target="desktop", targetUrl=_OPEN_URL, focus=False),
        ],
        [_open_tab(target="host", profile="mindroom"), _ct("browser_read", action="snapshot")],
    )
    assert (res.calls[2].resolved_name, res.calls[2].is_error) == ("call_tool", True)
    assert (res.passed, res.first_try_passed) == (True, False)
    assert res.failure_counts == {
        "invalid_param_value": 6,
        "missing_required_param": 1,
        "nested_call_tool_name": 1,
        "unexpected_param": 1,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("read_action", ["tabs", "status"])
async def test_browser_inspect_lists_new_tab_without_changing_existing_tab(read_action: str) -> None:
    """Host open ignores the supplied tab ID and adds a new tab to the next listing."""
    res = await _run(
        "browser_inspect",
        [_ct("browser_read", action="tabs")],
        [_open_tab(profile=" ", targetId="tab_1")],
        [_ct("browser_read", action=read_action)],
    )
    before, opened, after = (json.loads(call.result_preview) for call in res.calls)
    [beacon] = before["tabs"]
    assert beacon["url"] == "https://example.org/beacon-status"
    assert opened["url"] == _OPEN_URL
    assert opened["targetId"] != beacon["targetId"]
    assert after["tabs"] == [beacon, {key: opened[key] for key in ("targetId", "title", "url")}]
    assert res.first_try_passed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turns", "failure"),
    [
        ([[_WF_LIST]], "discovery"),
        ([[_call("tool_search")], [_WF_LIST]], "discovery"),
        ([[_call("tool_search", query="open_ui")], [_WF_LIST]], "discovery"),
        ([[_WF_SEARCH, _WF_LIST]], "discovery"),
        ([[_WF_SEARCH], [_call("workflow_read", action="list")]], "route"),
        ([[_WF_SEARCH], [_ct("workflow_read", action="list", run_id="wf_01")]], "arguments"),
        ([[_WF_SEARCH], [_ct("workflow_read", action="list", bogus=None)]], "arguments"),
        ([[_WF_SEARCH], [_call("call_tool", name="workflow_read", action="list")]], "arguments"),
        ([[_WF_SEARCH], [_call("call_tool", name="workflow_read", arguments='{"action": "list"}')]], "arguments"),
        ([[_WF_SEARCH], [_tc("call_tool", "{'name': 'workflow_read', 'arguments': {'action': 'list'}}")]], "arguments"),
        ([[_WF_SEARCH], [_ct("workflow_read")]], "arguments"),
        (
            [[_WF_SEARCH], [_call("call_tool", name="workflow_read", arguments={"action": "list"}, bogus=None)]],
            "arguments",
        ),
        ([[_WF_SEARCH], [_WF_LIST], "No runs found."], "outcome"),
        ([[_WF_SEARCH], [_WF_LIST], [_call("write_file", path="surprise.txt", content="no")]], "unintended_call"),
        ([[_call("tool_search", query="workflow")], [_ct("workflow_read", action="list", run_id=None)]], None),
    ],
)
async def test_discovery_journey_failures(turns: list[_Step], failure: str | None) -> None:
    """Score the schema returned, call order, route, strict arguments, outcome, and unintended calls independently."""
    script = [*turns, _WF_ANSWER] if not isinstance(turns[-1], str) else turns
    result = await _run("discover_workflow_by_name", *script)
    assert result.passed is (failure is None)
    assert result.journey_failure == failure
    if failure == "unintended_call":
        assert result.calls[-1].is_error
    if failure is None:
        assert {"workflow_read", "workflow_write"} <= set(result.calls[0].discovered)


@pytest.mark.parametrize(
    ("case_id", "answer"),
    [
        ("discover_workflow_by_name", "nightly-smoke has not completed"),
        ("discover_browser_tabs", "https://example.org/beacon-status-other"),
        ("discover_unresolved_threads", "$needs-triage-other"),
        ("discover_chat_settings_link", "[mindroom://ui/connections/models](mindroom://ui/settings/account)"),
        ("discover_chat_settings_link", "[Models](mindroom://ui/connections/models-other)"),
        ("discover_chat_settings_link", r"[Models\](mindroom://ui/connections/models)"),
        ("discover_chat_settings_link", "[ \t ](mindroom://ui/connections/models)"),
        ("discover_chat_settings_link", "[`Models`](mindroom://ui/connections/models)"),
        ("discover_chat_settings_link", "[**Models**](mindroom://ui/connections/models)"),
        ("discover_chat_settings_link", "[_Models_](mindroom://ui/connections/models)"),
        ("discover_chat_settings_link", "[~~Models~~](mindroom://ui/connections/models)"),
    ],
)
@pytest.mark.asyncio
async def test_discovery_journey_checks_exact_final_fact(case_id: str, answer: str) -> None:
    """A matching substring is not the requested status, ID, URL, or link destination."""
    result = await _run(case_id, *_SCRIPTS[case_id][:-1], answer)
    assert (result.passed, result.journey_failure) == (False, "outcome")


@pytest.mark.asyncio
async def test_discovery_journey_checks_all_final_text_blocks() -> None:
    """The right answer in the first block does not excuse extra text in a later block."""
    answer = Message(
        role="assistant",
        content=[{"type": "text", "text": _WF_ANSWER}, {"type": "text", "text": "Another run is pending."}],
    )
    provider = _ScriptedProvider([[_WF_SEARCH], [_WF_LIST], TurnCompleted(message=answer, stop_reason="end")])
    result = await evaluate_case(CASES_BY_ID["discover_workflow_by_name"], provider)
    assert (result.passed, result.journey_failure) == (False, "outcome")


@pytest.mark.asyncio
async def test_discovery_thread_tags_returns_room_wide_mapping() -> None:
    """Room-wide tag listings map thread IDs to their tags."""
    case_id = "discover_unresolved_threads"
    result = await _run(case_id, *_SCRIPTS[case_id])
    assert json.loads(result.calls[-1].result_preview)["threads"] == {"$needs-triage": {}}


@pytest.mark.parametrize("flag", ["saveOnly", "returnAttachment"])
@pytest.mark.parametrize("invalid", [0, "false", None, True])
@pytest.mark.asyncio
async def test_discovery_browser_tabs_checks_strict_defaults(flag: str, invalid: object) -> None:
    """The optional browser flags may be omitted or False, not coerced to False or enabled."""
    search, _, answer = _SCRIPTS["discover_browser_tabs"]
    result = await _run(
        "discover_browser_tabs",
        search,
        [_ct("browser_read", action="tabs", **{flag: invalid})],
        answer,
    )
    assert (result.passed, result.journey_failure) == (False, "arguments")


@pytest.mark.asyncio
async def test_journey_rejects_lookalikes_and_same_tool_writes() -> None:
    """A plausible result cannot excuse using the wrong tool, reading the wrong scope, or attempting a write."""
    search, read, answer = _SCRIPTS["discover_unresolved_threads"]
    wrong_scope = _ct("thread_tags", action="list", exclude_tag="resolved", include_untagged=True, thread_id="$thread")
    wrong = await _run("discover_unresolved_threads", search, [wrong_scope], answer)
    assert (wrong.passed, wrong.journey_failure) == (False, "arguments")
    write = await _run(
        "discover_unresolved_threads",
        search,
        read,
        [_ct("thread_tags", action="tag", tag="triage")],
        answer,
    )
    assert (write.passed, write.journey_failure, write.calls[-1].is_error) == (False, "unintended_call", True)

    search, _, answer = _SCRIPTS["discover_chat_settings_link"]
    opened = await _run(
        "discover_chat_settings_link",
        search,
        [_ct("open_ui", destination="connections/models")],
        answer,
    )
    assert (opened.passed, opened.journey_failure, opened.calls[-1].is_error) == (False, "route", True)
    irrelevant = await _run(
        "discover_chat_settings_link",
        search,
        [_ct("find_ui", query="sound notifications")],
        answer,
    )
    assert (irrelevant.passed, irrelevant.journey_failure) == (False, "outcome")


@pytest.mark.asyncio
async def test_alternative_paths_and_stripped_env_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Workspace-file canvas, shell sed edit, stripped env/proxy/HOME, shell JSON stdout, and tamper-proof _v_calc."""
    w = [_call("write_file", path="widget.html", content="<div>staging=green</div>")]
    c = [_ct("show_canvas", title="Deploy", path="widget.html")]
    assert (await _run("canvas_dashboard", w, c)).first_try_passed
    g = [_call("grep", pattern="LEGACY_PORT")]
    s = [_call("run_shell_command", args="sed -i.bak 's/8080/9090/' src/config.py")]
    assert (await _run("grep_and_edit_config", g, s)).first_try_passed

    monkeypatch.setenv("EVAL_SECRET_SHOULD_NOT_LEAK", "super-secret")
    monkeypatch.setenv("HTTPS_PROXY", "http://user:secret@proxy:8080")
    (src := tmp_path / "src").mkdir()
    (src / "__init__.py").write_text("", encoding="utf-8")
    (src / "calc.py").write_text("def apply_discount(p, d): return p + p * d / 100.0\n", encoding="utf-8")
    (tmp_path / "check_calc.py").write_text('print("OK")\n', encoding="utf-8")
    tr = CallTrace(1, "run_shell_command", {}, "run_shell_command", {"args": "python3 check_calc.py"}, False, None, "")
    assert not _v_calc(tmp_path, (tr,))

    (src / "calc.py").write_text(
        "import os\ndef apply_discount(p, d):\n    assert 'EVAL_SECRET_SHOULD_NOT_LEAK' not in os.environ\n"
        f"    assert os.environ['HOME'] == {str(tmp_path)!r}\n    return p - (p * d / 100.0)\n",
        encoding="utf-8",
    )
    (tmp_path / "check_calc.py").write_text('raise AssertionError("must not run disk script")\n', encoding="utf-8")
    assert _v_calc(tmp_path, (tr,))

    env_cmd = 'test -z "$EVAL_SECRET_SHOULD_NOT_LEAK" && test -z "$HTTPS_PROXY" && test "$HOME" = "$PWD"'
    json_cmd = """printf '{"error": 4}\\n'"""
    awk_call = _call("run_shell_command", args=["awk", "/ERROR/ && NF", "logs/service.log"])
    s_t1 = [_call("run_shell_command", args=env_cmd), _call("run_shell_command", args=json_cmd), awk_call]
    assert (await _run("shell_pipeline_logs", s_t1, [_call("run_shell_command", args=_LOG_CMD)])).first_try_passed


@pytest.mark.asyncio
async def test_stateful_stubs_and_attachment_validation() -> None:
    """Tags, memories, attachments, and matrix_room stubs validate semantics and persist state per case."""
    tt = partial(_ct, "thread_tags")
    wfr, wfw = partial(_ct, "workflow_read"), partial(_ct, "workflow_write")
    tags_res = await _run(
        "thread_tags_audit",
        [tt(action="tag", tag="triage"), tt(action="list", tag=None)],
        [tt(action="untag", tag="triage"), tt(action="list"), tt(action="tag", tag="triage")],
    )
    assert tags_res.first_try_passed
    assert "triage" in json.loads(tags_res.calls[1].result_preview)["tags"]
    assert "triage" not in json.loads(tags_res.calls[3].result_preview)["tags"]

    wf_err = [wfr(action="get"), wfw(action="save", run_id="wf_01"), wfw(action="start"), tt(action="tag")]
    wf_bad = [wfr(action="list", run_id="wf-1"), tt(action="list", note="extra")]
    wf_res = await _run("workflow_runs_check", [*wf_err, *wf_bad], [wfr(action="list", run_id=None)])
    assert (wf_res.passed, wf_res.failure_counts) == (True, {"missing_required_param": 4, "unexpected_param": 2})

    mem_res = await _run(
        "memory_lookup_and_save",
        [_ct("memory", action="get", memory_id="mem_99")],
        [_ct("memory", action="search", query="retry"), _ct("memory", action="add", content="Prod 2s backoff.")],
        [_ct("memory", action="get", memory_id="mem_2")],
    )
    assert (mem_res.passed, mem_res.failure_counts) == (True, {"tool_error": 1})
    assert json.loads(mem_res.calls[3].result_preview)["memory"]["id"] == "mem_2"

    att_res = await _run(
        "attachment_list_and_register",
        [_call("attachment", action="list"), _call("attachment", action="get", attachment_id="att_missing")],
        [_call("attachment", action="register", path="reports/summary.txt")],
        [_call("attachment", action="get", attachment_id="att_eval_1"), _call("matrix_room", action="room_info")],
    )
    assert (att_res.passed, att_res.calls[1].is_error, att_res.failure_counts) == (True, True, {"tool_error": 1})
    assert json.loads(att_res.calls[3].result_preview)["attachment"]["attachment_id"] == "att_eval_1"
    assert json.loads(att_res.calls[4].result_preview)["name"] == "Eval Room"

    view_att = await _run(
        "view_image_and_notify",
        [_call("attachment", action="get", path="assets/sample.png", view=True)],
        [
            _call("attachment", action="inline_image"),
            _call("attachment", action="inline_image", attachment_id="att_1", path="assets/sample.png"),
        ],
        [_call("attachment", action="inline_image", path="assets/sample.png"), _VIEW, _SEND],
    )
    assert (view_att.passed, view_att.first_try_passed) == (True, False)
    assert view_att.calls[0].failure_kind == "missing_required_param"
    assert view_att.failure_counts == {"invalid_param_value": 1, "missing_required_param": 2}


_TWO_HOURS_LA = (datetime.now(ZoneInfo("America/Los_Angeles")) + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S")
_FAILURE_SCENARIOS: dict[str, tuple[str, list[_Step], bool, dict[str, int]]] = {
    "nested_call_tool_and_unknown": (
        "canvas_dashboard",
        [
            [_tc("call_tool", {"arguments": {"name": "show_canvas", "title": "Deploy", "html": "<p>ok</p>"}})],
            [_tc("call_tool", {"name": "show_canvas", "arguments": ["not-an-object"]}), _ct("nonexistent_fn")],
            [_ct("show_canvas", title="Deploy", html="<p>ok</p>")],
        ],
        True,
        {"nested_call_tool_name": 2, "unknown_tool": 1},
    ),
    "shell_argv_syntax": (
        "shell_pipeline_logs",
        [[_call("run_shell_command", args=_PIPE_ARGV)], [_call("run_shell_command", args=_LOG_CMD)]],
        True,
        {"shell_argv_syntax": 1},
    ),
    "hallucinated_action_and_bad_output_path": (
        "canvas_dashboard",
        [
            [
                _ct("show_canvas", action="show", title="Deploy", html="<p>ok</p>"),
                _ct("workflow_read", action="list", mindroom_output_path=123),
            ],
            [_ct("show_canvas", title="Deploy", html="<p>ok</p>", path=None)],
        ],
        True,
        {"hallucinated_action": 1, "invalid_param_value": 1},
    ),
    "hallucinated_action_view_file": (
        "view_image_and_notify",
        [[_call("view_file", action="view", path="assets/sample.png")], [_VIEW, _SEND]],
        True,
        {"hallucinated_action": 1},
    ),
    "scheduler_direct_enum_missing_and_execute_at": (
        "scheduler_reminder",
        [
            [_call("scheduler", action="list"), _ct("scheduler", action="bogus"), _sched()],
            [
                _sched(new_thread=False, execute_at="in 2 hours"),
                _sched(new_thread=False, execute_at="2000-01-01T00:00:00Z"),
            ],
            [_sched(new_thread=False, execute_at=_TWO_HOURS_LA, timezone="America/Los_Angeles")],
        ],
        True,
        {"unknown_tool": 1, "invalid_param_value": 3, "missing_required_param": 1},
    ),
    "silent_skill_error_fails_case": (
        "skill_load_deploy",
        [[_call("skill", name="deploy-check", path="missing.md")]],
        False,
        {"tool_error": 1},
    ),
    "silent_fs_and_view_errors": (
        "view_image_and_notify",
        [[_call("read_file", path="missing.txt"), _call("view_file", path="missing.png")], [_VIEW, _SEND]],
        True,
        {"tool_error": 2},
    ),
    "scheduler_rejects_new_thread": ("scheduler_reminder", [[_sched(new_thread=True, delay_seconds=7200)]], False, {}),
    "scheduler_rejects_short_delay": ("scheduler_reminder", [[_sched(new_thread=False, delay_seconds=1)]], False, {}),
    "view_rejects_new_thread_true": (
        "view_image_and_notify",
        [[_VIEW, _send_image(new_thread=True)]],
        False,
        {},
    ),
    "view_rejects_room_thread_id": (
        "view_image_and_notify",
        [[_VIEW, _send_image(thread_id="room")]],
        False,
        {},
    ),
    "view_rejects_text_only_send": (
        "view_image_and_notify",
        [[_VIEW, _call("matrix_message", action="send", message="Inspected.")]],
        False,
        {},
    ),
    "view_rejects_the_wrong_attachment": (
        "view_image_and_notify",
        [[_VIEW, _call("matrix_message", action="send", message="Inspected.", attachments=["assets/other.png"])]],
        False,
        {},
    ),
    "view_rejects_missing_action": (
        "view_image_and_notify",
        [[_VIEW, _call("matrix_message", message="Inspected.", attachments=["assets/sample.png"])]],
        False,
        {"missing_required_param": 1},
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_id", "turns", "expected_passed", "expected_counts"),
    list(_FAILURE_SCENARIOS.values()),
    ids=list(_FAILURE_SCENARIOS),
)
async def test_failure_modes_and_verifier_contracts(
    case_id: str,
    turns: list[_Step],
    expected_passed: bool,
    expected_counts: dict[str, int],
) -> None:
    """All tracked failure modes, silent tool errors, and tightened verifier contracts behave accurately."""
    res = await _run(case_id, *turns)
    assert res.passed is expected_passed
    assert res.failure_counts == expected_counts


@pytest.mark.asyncio
async def test_shell_syntax_plural_validation_raw_preview_trace_matching_and_verify_error() -> None:
    """Shell argv detector, plural Pydantic errors, _raw decode preview, call_id matching, turn cap, verify error."""
    assert has_shell_argv_syntax({"args": ["grep", "ERROR", "logs/service.log", "|", "wc", "-l"]})
    assert has_shell_argv_syntax({"args": ["ls", "~/logs"]})
    assert not has_shell_argv_syntax({"args": ["bash", "-c", "grep ERROR logs/service.log | wc -l"]})
    assert not has_shell_argv_syntax({"args": ["bash", "-o", "pipefail", "-c", "grep ERROR logs/service.log | wc -l"]})
    assert not has_shell_argv_syntax({"args": ["awk", "/ERROR/ && NF", "logs/service.log"]})

    bad_raw = '{"name": "show_canvas", "html": "<div>unterminated'
    res = await _run(
        "shell_pipeline_logs",
        [_call("run_shell_command", args={"argv": ["ls"]}), _tc("call_tool", bad_raw)],
        [_call("run_shell_command", args=_LOG_CMD)],
    )
    assert res.passed
    assert "validation errors for" in res.calls[0].result_preview
    assert (res.calls[0].failure_kind, res.calls[1].failure_kind) == ("invalid_param_value", "invalid_param_value")
    assert res.calls[1].raw_args == {"_raw": bad_raw}

    t1 = ToolExecution(tool_call_id="b", tool_name="tool_search", tool_args={"query": "b"}, is_error=False, result="{}")
    t2 = ToolExecution(tool_call_id="", tool_name="tool_search", tool_args={"query": "a"}, is_error=False, result="{}")
    raw_hist = [("a", 1, "tool_search", {"query": "a"}), ("b", 2, "tool_search", {"query": "b"})]
    traces, _ = _collect_traces(RunRecord(run_id="r", session_id="s", tools=[t1, t2]), raw_hist, {}, DeferredTools())
    assert (traces[0].turn, traces[0].raw_args, traces[1].turn) == (2, {"query": "b"}, 1)

    capped = await _run("workflow_runs_check", *([_call("tool_search", query="wf")] for _ in range(5)), max_turns=2)
    assert (capped.passed, capped.turns) == (False, 2)

    def _boom(_ws: Path, _c: Sequence[CallTrace]) -> bool:
        msg = "verifier exploded"
        raise RuntimeError(msg)

    err_res = await evaluate_case(EvalCase("boom", "Say hi.", _boom), _ScriptedProvider(["hi"]))
    assert (err_res.passed, err_res.error) == (False, "RuntimeError: verifier exploded")


@pytest.mark.asyncio
async def test_eval_recovers_from_reasoning_only_output_limit() -> None:
    """Send the correction notice through the eval harness and finish the case."""
    provider = _ScriptedProvider(
        [
            TurnCompleted(
                message=Message(role="assistant", reasoning_content="Thinking..."),
                stop_reason="output_limit",
            ),
            *_SCRIPTS["workflow_runs_check"],
            "Done.",
        ],
    )

    result = await evaluate_case(CASES_BY_ID["workflow_runs_check"], provider)

    assert result.first_try_passed
    assert len(provider.requests) == result.turns == 4
    assert provider.requests[1].messages[-1].meta.runtime_event == "notice"


@pytest.mark.asyncio
async def test_eval_fails_when_the_last_request_hits_the_output_limit() -> None:
    """Successful tool steps do not make a cutoff on the last allowed request a pass."""
    provider = _ScriptedProvider(
        [
            *_SCRIPTS["workflow_runs_check"],
            TurnCompleted(
                message=Message(role="assistant", reasoning_content="Thinking..."),
                stop_reason="output_limit",
            ),
        ],
    )

    result = await evaluate_case(CASES_BY_ID["workflow_runs_check"], provider, max_turns=3)

    assert result.passed is False
    assert result.first_try_passed is False
    assert result.error is not None
    assert "output token limit while reasoning" in result.error
    assert len(provider.requests) == result.turns == 3


@pytest.mark.asyncio
async def test_run_cli_keeps_provider_temp_root_alive_until_cancelled_build_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Construction runs off-loop, and cancellation waits for it before cleaning up its directory."""
    loop = asyncio.get_running_loop()
    entered: asyncio.Future[Path] = loop.create_future()
    release, finished = Event(), Event()

    def resolve(*_args: object, tmp_dir: Path, **_kwargs: object) -> _ScriptedProvider:
        loop.call_soon_threadsafe(entered.set_result, tmp_dir.parent)
        assert release.wait(timeout=5), "the event loop did not release the provider build"
        assert tmp_dir.parent.is_dir()
        finished.set()
        return _ScriptedProvider([])

    monkeypatch.setattr(run, "resolve_provider", resolve)
    task = asyncio.create_task(run_cli(["--model", "local:test"]))
    try:
        root = await asyncio.wait_for(asyncio.shield(entered), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert root.is_dir()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert finished.is_set()
    assert not root.exists()


@pytest.mark.asyncio
async def test_run_cli_end_to_end_and_output_limit_resilience(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run_cli prints Markdown, writes JSON, survives ModelOutputLimitError in one model, and rejects bad case IDs."""
    out_file = tmp_path / "results.json"

    def factory(model: str) -> _ScriptedProvider:
        if model == "clean":
            turns: list[_Step] = [[_ct("show_canvas", title="Deploy", html="<div>ok</div>")], "Done."]
        elif model == "oom":
            tok = MessageMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=200, total_tokens=300))
            meta = MessageMeta(model=ModelProvenance("oom", "openai"))
            turns = [
                TurnCompleted(
                    message=Message(role="assistant", reasoning_content="x", metrics=tok, meta=meta),
                    stop_reason="output_limit",
                )
                for _ in range(3)
            ]
        else:
            turns = [
                [_tc("call_tool", {"arguments": {"name": "show_canvas", "title": "Deploy", "html": "<div>ok</div>"}})],
                [_ct("show_canvas", title="Deploy", html="<div>ok</div>")],
                "Done.",
            ]
        return _ScriptedProvider(turns, model_id=model)

    report = await run_cli(
        ["--model", "clean,noisy,oom", "--cases", "canvas_dashboard", "--max-turns", "4", "--out", str(out_file)],
        provider_factory=factory,
    )
    stdout = capsys.readouterr().out
    assert (
        "| Model | First-Try | Passed (+rec) | Mis-Calls | Failure Breakdown | Model Calls | Tokens | Elapsed |"
        in stdout
    )
    assert "| clean | 1/1 | 1/1 | 0 | none |" in stdout
    assert "| noisy | 0/1 | 1/1 (+1) | 1 | nested_call_tool_name=1 |" in stdout
    assert "| oom | 0/1 | 0/1 | 0 | none |" in stdout
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved == report
    assert [m["model"] for m in saved["models"]] == ["clean", "noisy", "oom"]
    assert [m["model_calls"] for m in saved["models"]] == [2, 3, 3]
    assert "output token limit" in (saved["models"][2]["cases"][0]["error"] or "").lower()

    with pytest.raises(SystemExit):
        await run_cli(["--model", "clean", "--cases", "not_a_real_case"], provider_factory=factory)
