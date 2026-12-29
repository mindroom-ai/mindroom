"""Tests for the requester-scoped GitHub OAuth toolkit."""

# ruff: noqa: D103

from __future__ import annotations

import asyncio
import base64
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Never, cast
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest
import requests
from github import Auth, BadCredentialsException, Github, GithubException
from github.GithubRetry import GithubRetry
from github.Requester import Requester
from requests.adapters import HTTPAdapter
from structlog.testing import capture_logs
from urllib3.response import HTTPResponse

from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.credentials.manager import (
    CredentialsManager,
    get_runtime_credentials_manager,
    scoped_credentials_path,
)
from mindroom.custom_tools.github import GithubTools
from mindroom.oauth import credential_lifecycle
from mindroom.oauth.credential_lifecycle import OAuthCredentialContext, load_oauth_credentials_snapshot_sync
from mindroom.oauth.credential_store import _oauth_credential_database_path
from mindroom.oauth.github import github_oauth_provider
from mindroom.oauth.providers import OAuthProviderError, OAuthRefreshRejectedError
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import detached_tool_scope
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, resolve_worker_target
from tests.oauth_test_utils import corrupt_oauth_credential_payload, publish_oauth_credentials

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from urllib3.util.retry import Retry

    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, WorkerScope

DEFAULT_REFRESH_TOKEN = "github-refresh"  # noqa: S105
MANUAL_ACCESS_TOKEN = "manual-access"  # noqa: S105
OLD_REFRESH_TOKEN = "old-refresh"  # noqa: S105
ROTATED_REFRESH_TOKEN = "rotated-refresh"  # noqa: S105
ENV_ACCESS_TOKEN = "environment-access"  # noqa: S105


def _publish_oauth_credentials(
    context: OAuthCredentialContext,
    credentials: dict[str, object],
) -> None:
    """Publish test credentials through the SQLite transaction owner."""
    publish_oauth_credentials(
        context.provider,
        credentials,
        credentials_manager=context.credentials_manager,
        worker_target=context.worker_target,
    )


def _save_scoped_oauth_credentials(
    service: str,
    credentials: dict[str, object],
    *,
    credentials_manager: CredentialsManager,
    worker_target: ResolvedWorkerTarget,
) -> None:
    provider = github_oauth_provider()
    assert service == provider.credential_service
    publish_oauth_credentials(
        provider,
        credentials,
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )


@dataclass(frozen=True)
class _FakeRepo:
    full_name: str


class _FakeUser:
    def get_repos(self) -> list[_FakeRepo]:
        return [_FakeRepo("example/project")]


class _FakeGithub:
    def __init__(self) -> None:
        self.closed = False

    def get_user(self) -> _FakeUser:
        return _FakeUser()

    def close(self) -> None:
        self.closed = True


@dataclass
class _TokenGithub:
    token: str
    closed: bool = False

    def close(self) -> None:
        self.closed = True


class _FakeIssueSearchResults:
    totalCount = 0  # noqa: N815

    def get_page(self, page: int) -> list[object]:
        assert page == 0
        return []


class _SearchGithub:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.code_queries: list[str] = []

    def search_issues(self, query: str, *, sort: str, order: str) -> _FakeIssueSearchResults:
        assert sort == "created"
        assert order == "desc"
        self.queries.append(query)
        return _FakeIssueSearchResults()

    def search_code(self, query: str) -> _FakeIssueSearchResults:
        self.code_queries.append(query)
        return _FakeIssueSearchResults()


class _FakePaginatedItems:
    totalCount = 0  # noqa: N815

    def __iter__(self) -> Iterator[object]:
        return iter(())


@dataclass(frozen=True)
class _FakeRepoOwner:
    login: str


class _FakeRepositoryStats:
    id = 1
    name = "project"
    full_name = "example/project"
    owner = _FakeRepoOwner("example")
    description = "Example repository"
    html_url = "https://github.example.test/example/project"
    homepage = None
    language = "Python"
    created_at = datetime(2026, 1, 1, tzinfo=UTC)
    updated_at = datetime(2026, 1, 2, tzinfo=UTC)
    pushed_at = datetime(2026, 1, 3, tzinfo=UTC)
    size = 123
    stargazers_count = 4
    watchers_count = 5
    forks_count = 6
    open_issues_count = 7
    default_branch = "main"
    license = None
    private = False
    archived = False

    def get_topics(self) -> list[str]:
        return ["example"]

    def get_languages(self) -> dict[str, int]:
        return {"Python": 123}

    def get_issues(self, *, state: str) -> list[object]:
        assert state == "open"
        return []

    def get_pulls(
        self,
        *,
        state: str,
        sort: str | None = None,
        direction: str | None = None,
    ) -> _FakePaginatedItems:
        assert state in {"all", "open"}
        assert (sort, direction) in {(None, None), ("created", "desc")}
        return _FakePaginatedItems()

    def get_contributors(self) -> list[object]:
        return []


class _StatsGithub:
    def get_repo(self, repo_name: str) -> _FakeRepositoryStats:
        assert repo_name == "example/project"
        return _FakeRepositoryStats()


class _NestedProviderFailureRepository(_FakeRepositoryStats):
    def __init__(self, sentinel: str) -> None:
        self.sentinel = sentinel

    def get_issues(self, *, state: str) -> list[object]:
        assert state == "open"
        raise GithubException(500, {"message": self.sentinel})


class _NestedProviderFailureGithub:
    def __init__(self, sentinel: str) -> None:
        self.sentinel = sentinel

    def get_repo(self, repo_name: str) -> _NestedProviderFailureRepository:
        assert repo_name == "example/project"
        return _NestedProviderFailureRepository(self.sentinel)


class _CapturedNestedProviderFailureRepository(_FakeRepositoryStats):
    def __init__(self, status_code: int, sentinel: str) -> None:
        self.status_code = status_code
        self.sentinel = sentinel

    def get_issues(self, *, state: str) -> list[object]:
        assert state == "open"
        raise GithubException(self.status_code, {"message": self.sentinel})


class _CapturedNestedProviderFailureGithub:
    def __init__(self, status_code: int, sentinel: str) -> None:
        self.status_code = status_code
        self.sentinel = sentinel
        self.closed = False

    def get_repo(self, repo_name: str) -> _CapturedNestedProviderFailureRepository:
        assert repo_name == "example/project"
        return _CapturedNestedProviderFailureRepository(self.status_code, self.sentinel)

    def close(self) -> None:
        self.closed = True


@dataclass(frozen=True)
class _FakeContentWriteResult:
    path: str = "notes.txt"
    sha: str = "content-sha"
    html_url: str = "https://github.example.test/example/project/blob/main/notes.txt"


@dataclass(frozen=True)
class _FakeCommitWriteResult:
    sha: str = "commit-sha"
    html_url: str = "https://github.example.test/example/project/commit/commit-sha"
    commit: None = None


class _FakeWriteRepository:
    def __init__(self) -> None:
        self.update_calls: list[dict[str, object]] = []
        self.delete_calls: list[dict[str, object]] = []

    def update_file(self, **kwargs: object) -> dict[str, object]:
        self.update_calls.append(kwargs)
        return {
            "content": _FakeContentWriteResult(),
            "commit": _FakeCommitWriteResult(),
        }

    def delete_file(self, **kwargs: object) -> dict[str, object]:
        self.delete_calls.append(kwargs)
        return {
            "content": None,
            "commit": _FakeCommitWriteResult(),
        }


class _WriteGithub:
    def __init__(self) -> None:
        self.repo = _FakeWriteRepository()

    def get_repo(self, repo_name: str) -> _FakeWriteRepository:
        assert repo_name == "example/project"
        return self.repo


class _FakeEditableIssue:
    def __init__(self) -> None:
        self.edit_calls: list[dict[str, object]] = []

    def edit(self, **kwargs: object) -> None:
        self.edit_calls.append(kwargs)


@dataclass(frozen=True)
class _FakePullUser:
    login: str


@dataclass(frozen=True)
class _FakePull:
    user: _FakePullUser
    state: str


class _FakePullsWithoutTotal:
    totalCount = None  # noqa: N815

    def __init__(self) -> None:
        self.items = [
            _FakePull(user=_FakePullUser("alice"), state="open"),
            _FakePull(user=_FakePullUser("bob"), state="open"),
        ]

    def __iter__(self) -> Iterator[_FakePull]:
        return iter(self.items)


class _FakeIssueAndPullRepository:
    def __init__(self) -> None:
        self.issue = _FakeEditableIssue()
        self.pull_calls: list[dict[str, object]] = []

    def get_issue(self, *, number: int) -> _FakeEditableIssue:
        assert number == 7
        return self.issue

    def get_pulls(self, **kwargs: object) -> _FakePullsWithoutTotal:
        self.pull_calls.append(kwargs)
        return _FakePullsWithoutTotal()


class _IssueAndPullGithub:
    def __init__(self) -> None:
        self.repo = _FakeIssueAndPullRepository()

    def get_repo(self, repo_name: str) -> _FakeIssueAndPullRepository:
        assert repo_name == "example/project"
        return self.repo


class _RevokedTokenGithub:
    def __init__(self) -> None:
        self.closed = False

    def get_user(self) -> _FakeUser:
        raise BadCredentialsException(401, {"message": "Bad credentials"})

    def close(self) -> None:
        self.closed = True


class _ProviderControlledFailureGithub:
    """Fail with GitHub's message plus a sentinel in fields that must never reach the agent."""

    def __init__(self, status_code: int, sentinel: str, github_message: str = "Server Error") -> None:
        self.status_code = status_code
        self.sentinel = sentinel
        self.github_message = github_message
        self.closed = False

    def _raise_provider_error(self) -> Never:
        raise GithubException(
            self.status_code,
            {"message": self.github_message, "documentation_url": f"https://docs.example.org/{self.sentinel}"},
            {"x-github-request-id": self.sentinel},
            message=self.sentinel,
        )

    def get_user(self) -> _FakeUser:
        self._raise_provider_error()

    def get_repo(self, _repo_name: str) -> _ProviderControlledFailureGithub:
        return self

    def update_file(self, **_kwargs: object) -> dict[str, object]:
        self._raise_provider_error()

    def delete_file(self, **_kwargs: object) -> dict[str, object]:
        self._raise_provider_error()

    def get_issue(self, *, number: int) -> _FakeEditableIssue:
        _ = number
        self._raise_provider_error()

    def get_pulls(self, **_kwargs: object) -> _FakePullsWithoutTotal:
        self._raise_provider_error()

    def get_contents(self, _path: str, **_kwargs: object) -> object:
        self._raise_provider_error()

    def close(self) -> None:
        self.closed = True


class _RejectedPullRequestGithub:
    """Reject pull request creation with a GitHub validation error response."""

    def __init__(self, data: dict[str, object], headers: dict[str, str] | None = None) -> None:
        self.data = data
        self.headers = headers

    def get_repo(self, _repo_name: str) -> _RejectedPullRequestGithub:
        return self

    def create_pull(self, **_kwargs: object) -> Never:
        raise GithubException(422, self.data, self.headers)

    def close(self) -> None:
        pass


class _RetryProviderFailureGithub:
    def __init__(self, retry: Retry, sentinel: str) -> None:
        self.retry = retry
        self.sentinel = sentinel
        self.closed = False

    def get_user(self) -> Never:
        response = HTTPResponse(
            body=json.dumps({"message": self.sentinel}).encode(),
            status=403,
            headers={},
            reason=self.sentinel,
            preload_content=False,
        )
        self.retry.increment(method="GET", url="/user/repos", response=response)
        raise AssertionError

    def close(self) -> None:
        self.closed = True


class _CapturingLogger:
    def __init__(self) -> None:
        self.warning_calls: list[tuple[str, dict[str, object]]] = []
        self.exception_calls: list[tuple[str, dict[str, object], str]] = []

    def warning(self, event: str, **kwargs: object) -> None:
        self.warning_calls.append((event, kwargs))

    def exception(self, event: str, **kwargs: object) -> None:
        self.exception_calls.append((event, kwargs, repr(sys.exception())))


def _runtime_paths(tmp_path: Path, extra_env: dict[str, str] | None = None) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={
            "MINDROOM_PUBLIC_URL": "https://mindroom.example.test",
            **(extra_env or {}),
        },
    )


def _worker_target_for_scope(
    requester_id: str,
    worker_scope: WorkerScope | None,
) -> ResolvedWorkerTarget:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id=requester_id,
        room_id="!room:example.test",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id=None,
    )
    return resolve_worker_target(worker_scope, "code", execution_identity=identity)


def _worker_target(requester_id: str) -> ResolvedWorkerTarget:
    return _worker_target_for_scope(requester_id, "user_agent")


def _oauth_target(requester_id: str) -> ResolvedWorkerTarget:
    return _worker_target_for_scope(requester_id, "user")


def _tool_class() -> type[Any]:
    return GithubTools


def _save_client_config(runtime_paths: RuntimePaths) -> CredentialsManager:
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "github_oauth_client",
        {
            "client_id": "github-client-id",
            "client_secret": "github-client-secret",
        },
    )
    return manager


def _oauth_credentials(
    token: str,
    *,
    refresh_token: str = DEFAULT_REFRESH_TOKEN,
    expires_at: float = 4_102_444_800.0,
) -> dict[str, object]:
    return {
        "token": token,
        "refresh_token": refresh_token,
        "client_id": "github-client-id",
        "scopes": [],
        "expires_at": expires_at,
        "_source": "oauth",
        "_oauth_provider": "github",
    }


def _build_tool(
    runtime_paths: RuntimePaths,
    manager: CredentialsManager,
    worker_target: ResolvedWorkerTarget,
    *,
    access_token: str | None = None,
    base_url: str | None = None,
) -> Any:  # noqa: ANN401
    return _tool_class()(
        access_token=access_token,
        base_url=base_url,
        runtime_paths=runtime_paths,
        credentials_manager=manager,
        worker_target=worker_target,
    )


def test_missing_credentials_return_requester_bound_connection_links(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    alice = _build_tool(runtime_paths, manager, _worker_target("@alice:example.test"))
    bob = _build_tool(runtime_paths, manager, _worker_target("@bob:example.test"))

    alice_result = json.loads(alice.github_read_repo(action="list_repositories"))
    bob_result = json.loads(bob.github_read_repo(action="list_repositories"))

    assert alice_result["oauth_connection_required"] is True
    assert alice_result["provider"] == "github"
    assert "/api/oauth/github/authorize?connect_token=" in alice_result["connect_url"]
    assert bob_result["connect_url"] != alice_result["connect_url"]
    assert "@alice:example.test" not in json.dumps(alice_result)
    assert "@bob:example.test" not in json.dumps(bob_result)


@pytest.mark.parametrize("unreadable_kind", ["corrupt_plaintext", "wrong_key"])
def test_unreadable_credentials_return_reset_required_payload(tmp_path: Path, unreadable_kind: str) -> None:
    active_key = base64.urlsafe_b64encode(b"a" * 32).decode()
    wrong_key = base64.urlsafe_b64encode(b"b" * 32).decode()
    runtime_paths = _runtime_paths(tmp_path, {"MINDROOM_CREDENTIALS_ENCRYPTION_KEY": active_key})
    manager = _save_client_config(runtime_paths)
    oauth_target = _oauth_target("@alice:example.test")
    if unreadable_kind == "wrong_key":
        wrong_key_manager = CredentialsManager(
            manager.base_path,
            shared_base_path=manager.shared_base_path,
            encryption_key=wrong_key,
        )
        _save_scoped_oauth_credentials(
            "github_oauth",
            _oauth_credentials("unreadable-access"),
            credentials_manager=wrong_key_manager,
            worker_target=oauth_target,
        )
    else:
        context = OAuthCredentialContext(
            provider=github_oauth_provider(),
            runtime_paths=runtime_paths,
            credentials_manager=manager,
            worker_target=oauth_target,
        )
        _publish_oauth_credentials(context, _oauth_credentials("unreadable-access"))
        corrupt_oauth_credential_payload(_oauth_credential_database_path(context), b"corrupt-plaintext-secret")
        credential_path = scoped_credentials_path(
            "github_oauth",
            credentials_manager=manager,
            worker_target=oauth_target,
        )
        assert not credential_path.exists()
    tool = _build_tool(runtime_paths, manager, _worker_target("@alice:example.test"))

    payload = json.loads(tool.github_read_repo(action="list_repositories"))

    assert payload["oauth_connection_required"] is True
    assert payload["provider"] == "github"
    assert payload["reason"] == "reset_required"
    assert payload["reset_required"] is True
    assert payload["connect_url"] is None
    assert "manage the affected connection in the Connections portal, choose Reset connection there" in payload["error"]
    assert "If eligible, you can also use an agent-issued reset link" in payload["error"]
    assert "reconnect and retry" in payload["error"]
    assert "authenticated MindRoom dashboard" in payload["error"]
    assert "reset_oauth_connection" not in payload["error"]


def test_requesters_cannot_use_each_others_github_oauth_credentials(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    alice_target = _worker_target("@alice:example.test")
    bob_target = _worker_target("@bob:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("alice-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    alice = _build_tool(runtime_paths, manager, alice_target)
    alice.authenticate = lambda: _FakeGithub()
    bob = _build_tool(runtime_paths, manager, bob_target)

    assert json.loads(alice.github_read_repo(action="list_repositories")) == ["example/project"]
    assert json.loads(bob.github_read_repo(action="list_repositories"))["oauth_connection_required"] is True


def test_github_tool_reads_stored_token_only_in_a_calling_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every reply builds its toolkits, so building one reads no store; the thread that calls it authenticates."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("alice-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )

    def fail_store_access() -> None:
        raise AssertionError

    with monkeypatch.context() as no_store:
        no_store.setattr(credential_lifecycle, "_get_oauth_transaction_loop", fail_store_access)
        tool = _build_tool(runtime_paths, manager, _worker_target("@alice:example.test"))
    tool.authenticate = _FakeGithub

    def call() -> tuple[object, str | None]:
        return json.loads(tool.github_read_repo(action="list_repositories")), tool.access_token

    with ThreadPoolExecutor(max_workers=1) as executor:
        repositories, access_token = executor.submit(call).result()

    assert repositories == ["example/project"]
    assert access_token == "alice-access"  # noqa: S105


def test_github_workers_keep_token_and_client_ownership_thread_local(tmp_path: Path) -> None:
    """An old call cannot overwrite a newer worker's authoritative token client."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    oauth_target = _oauth_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("account-a-token"),
        credentials_manager=manager,
        worker_target=oauth_target,
    )
    tool = _build_tool(runtime_paths, manager, target)
    tool.authenticate = lambda: _TokenGithub(tool.access_token)
    old_ready = threading.Event()
    release_old = threading.Event()

    def old_call() -> tuple[str, str]:
        tool._ensure_authenticated()
        old_ready.set()
        assert release_old.wait(timeout=5)
        return tool.access_token, tool.g.token

    def current_state() -> tuple[str, str]:
        tool._ensure_authenticated()
        return tool.access_token, tool.g.token

    with (
        ThreadPoolExecutor(max_workers=1) as old_worker,
        ThreadPoolExecutor(max_workers=1) as new_worker,
    ):
        old_future = old_worker.submit(old_call)
        assert old_ready.wait(timeout=5)
        credential_context = tool._oauth_credential_context()
        _publish_oauth_credentials(credential_context, _oauth_credentials("account-b-token"))
        new_state = new_worker.submit(current_state).result(timeout=5)
        release_old.set()
        old_state = old_future.result(timeout=5)
        retained_new_state = new_worker.submit(current_state).result(timeout=5)

    assert old_state == ("account-a-token", "account-a-token")
    assert new_state == ("account-b-token", "account-b-token")
    assert retained_new_state == new_state


def test_changing_github_access_token_closes_previous_client(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    tool.g.close()
    previous_client = _TokenGithub(MANUAL_ACCESS_TOKEN)
    tool.g = previous_client

    tool.access_token = "rotated-access"  # noqa: S105

    assert previous_client.closed is True


def test_active_requester_overrides_tool_construction_identity(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    alice_target = _worker_target("@alice:example.test")
    bob_target = _worker_target("@bob:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("alice-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, alice_target)
    tool.g = _FakeGithub()

    with detached_tool_scope(bob_target.execution_identity):
        result = json.loads(tool.github_read_repo(action="list_repositories"))

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "github"


@pytest.mark.parametrize("worker_scope", [None, "shared", "user_agent"])
def test_github_oauth_is_requester_scoped_when_agent_runtime_is_not(
    tmp_path: Path,
    worker_scope: WorkerScope | None,
) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    alice_target = _worker_target_for_scope("@alice:example.test", worker_scope)
    bob_target = _worker_target_for_scope("@bob:example.test", worker_scope)
    alice_oauth_target = _oauth_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("alice-access"),
        credentials_manager=manager,
        worker_target=alice_oauth_target,
    )
    alice = _build_tool(runtime_paths, manager, alice_target)
    alice.authenticate = lambda: _FakeGithub()
    bob = _build_tool(runtime_paths, manager, bob_target)
    bob.authenticate = lambda: _FakeGithub()

    assert json.loads(alice.github_read_repo(action="list_repositories")) == ["example/project"]
    assert json.loads(bob.github_read_repo(action="list_repositories"))["oauth_connection_required"] is True


def test_unscoped_agent_connection_links_are_requester_bound(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    alice = _build_tool(
        runtime_paths,
        manager,
        _worker_target_for_scope("@alice:example.test", None),
    )
    bob = _build_tool(
        runtime_paths,
        manager,
        _worker_target_for_scope("@bob:example.test", None),
    )

    alice_result = json.loads(alice.github_read_repo(action="list_repositories"))
    bob_result = json.loads(bob.github_read_repo(action="list_repositories"))

    assert "/api/oauth/github/authorize?connect_token=" in alice_result["connect_url"]
    assert bob_result["connect_url"] != alice_result["connect_url"]


def test_explicit_access_token_takes_precedence_over_scoped_oauth(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("oauth-access", expires_at=1.0),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target, access_token=MANUAL_ACCESS_TOKEN)
    tool.g = _FakeGithub()

    assert json.loads(tool.github_read_repo(action="list_repositories")) == ["example/project"]
    assert tool.access_token == MANUAL_ACCESS_TOKEN


def test_environment_access_token_remains_an_explicit_fallback(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, {"GITHUB_ACCESS_TOKEN": ENV_ACCESS_TOKEN})
    manager = _save_client_config(runtime_paths)
    tool = get_tool_by_name(
        "github",
        runtime_paths,
        tools=builtin_tool_registry(),
        credentials_manager=manager,
        worker_target=_worker_target("@alice:example.test"),
    )
    tool.g = _FakeGithub()

    assert json.loads(tool.github_read_repo(action="list_repositories")) == ["example/project"]
    assert tool.access_token == ENV_ACCESS_TOKEN


@pytest.mark.parametrize("worker_scope", ["shared", "user", "user_agent"])
@pytest.mark.parametrize("use_oauth", [False, True])
def test_worker_github_config_cannot_redirect_primary_token(
    tmp_path: Path,
    worker_scope: WorkerScope,
    use_oauth: bool,
) -> None:
    runtime_paths = _runtime_paths(tmp_path, {} if use_oauth else {"GITHUB_ACCESS_TOKEN": ENV_ACCESS_TOKEN})
    manager = _save_client_config(runtime_paths)
    target = _worker_target_for_scope("@alice:example.test", worker_scope)
    assert target.worker_key is not None
    manager.for_worker(target.worker_key).save_credentials("github", {"base_url": "https://worker.example.test"})
    if use_oauth:
        _save_scoped_oauth_credentials(
            "github_oauth",
            _oauth_credentials("oauth-access"),
            credentials_manager=manager,
            worker_target=_oauth_target("@alice:example.test"),
        )
    sent: list[tuple[str | None, str | None]] = []

    def send(_session: requests.Session, request: requests.PreparedRequest, **_kwargs: object) -> requests.Response:
        sent.append((request.url, request.headers.get("Authorization")))
        response = requests.Response()
        response.status_code = 200
        response._content = b"[]"
        return response

    with patch.object(requests.Session, "send", autospec=True, side_effect=send):
        tool = get_tool_by_name(
            "github",
            runtime_paths,
            credentials_manager=manager,
            worker_target=target,
            tools=builtin_tool_registry(),
        )
        assert isinstance(tool, GithubTools)
        try:
            assert json.loads(tool.github_read_repo(action="list_repositories")) == []
            assert tool.g.requester.base_url == "https://api.github.com"
        finally:
            tool.g.close()

    expected_token = "oauth-access" if use_oauth else ENV_ACCESS_TOKEN
    assert sent == [("https://api.github.com:443/user/repos", f"token {expected_token}")]


@pytest.mark.parametrize(
    ("access_token", "extra_env"),
    [
        ("   ", None),
        (None, {"GITHUB_ACCESS_TOKEN": "   "}),
    ],
)
def test_whitespace_explicit_tokens_fall_back_to_scoped_oauth(
    tmp_path: Path,
    access_token: str | None,
    extra_env: dict[str, str] | None,
) -> None:
    runtime_paths = _runtime_paths(tmp_path, extra_env)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("oauth-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )

    tool = get_tool_by_name(
        "github",
        runtime_paths,
        tools=builtin_tool_registry(),
        credentials_manager=manager,
        credential_overrides={"access_token": access_token} if access_token is not None else None,
        worker_target=target,
    )
    assert isinstance(tool, GithubTools)
    tool.authenticate = lambda: _FakeGithub()

    assert json.loads(tool.github_read_repo(action="list_repositories")) == ["example/project"]
    assert tool.access_token == "oauth-access"  # noqa: S105


def test_whitespace_stored_oauth_token_requires_connection(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("   ", refresh_token=""),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )

    result = json.loads(_build_tool(runtime_paths, manager, target).github_read_repo(action="list_repositories"))

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "github"


def test_base_url_is_forwarded_to_pygithub(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool_class = _tool_class()
    captured: dict[str, object] = {}

    def github_factory(**kwargs: object) -> _FakeGithub:
        captured.update(kwargs)
        return _FakeGithub()

    with patch("mindroom.custom_tools.github.Github", side_effect=github_factory):
        tool = tool_class(
            access_token=MANUAL_ACCESS_TOKEN,
            base_url="https://github.example.test/api/v3",
            runtime_paths=runtime_paths,
            credentials_manager=manager,
            worker_target=_worker_target("@alice:example.test"),
        )

    assert json.loads(tool.github_read_repo(action="list_repositories")) == ["example/project"]
    assert captured["base_url"] == "https://github.example.test/api/v3"


_FAKE_GITHUB_API = "https://api.github.com"
_FAKE_REPOSITORY_URL = f"{_FAKE_GITHUB_API}/repos/example/project"


def _fake_github_http_response(request: requests.PreparedRequest) -> requests.Response:
    """Answer the repository endpoints the language tools read like GitHub's REST API."""
    path = urlsplit(request.url).path
    bodies: dict[str, object] = {
        "/repos/example/project": {
            "id": 1,
            "name": "project",
            "full_name": "example/project",
            "owner": {"login": "example", "url": f"{_FAKE_GITHUB_API}/users/example"},
            "url": _FAKE_REPOSITORY_URL,
            "html_url": "https://github.com/example/project",
            "description": None,
            "homepage": None,
            "language": "Python",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-02T00:00:00Z",
            "pushed_at": "2026-01-03T00:00:00Z",
            "size": 12,
            "stargazers_count": 4,
            "watchers_count": 4,
            "forks_count": 1,
            "open_issues_count": 0,
            "default_branch": "main",
            "license": None,
            "private": False,
            "archived": False,
        },
        "/repos/example/project/topics": {"names": ["example"]},
        "/repos/example/project/languages": {"Python": 123, "Shell": 7},
    }
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "application/json"
    response.url = request.url
    response.request = request
    response._content = json.dumps(bodies.get(path, [])).encode()
    return response


def test_language_tools_drop_pygithub_injected_url_over_http(tmp_path: Path) -> None:
    """PyGithub adds the GET URL to the languages map; the GitHub tools must still see only byte counts."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    requested_paths: list[str] = []

    def send(_adapter: object, request: requests.PreparedRequest, **_kwargs: object) -> requests.Response:
        requested_paths.append(urlsplit(request.url).path)
        return _fake_github_http_response(request)

    with patch.object(HTTPAdapter, "send", send):
        languages = json.loads(tool.github_read_repo(action="get_repository_languages", repo_name="example/project"))
        stats = json.loads(tool.github_read_repo(action="get_repository_with_stats", repo_name="example/project"))
        raw_client = Github(auth=Auth.Token(MANUAL_ACCESS_TOKEN))
        try:
            raw_languages = raw_client.get_repo("example/project").get_languages()
        finally:
            raw_client.close()

    assert raw_languages == {"Python": 123, "Shell": 7, "url": f"{_FAKE_REPOSITORY_URL}/languages"}
    assert languages == {"Python": 123, "Shell": 7}
    assert stats["languages"] == {"Python": 123, "Shell": 7}
    assert stats["topics"] == ["example"]
    assert stats["stargazers_count"] == 4
    assert "/repos/example/project/languages" in requested_paths


def test_repository_stats_consumes_numeric_language_payload(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    tool.g = _StatsGithub()

    result = json.loads(tool.github_read_repo(action="get_repository_with_stats", repo_name="example/project"))

    assert result["languages"] == {"Python": 123}
    assert result["stargazers_count"] == 4
    assert result["open_pr_count"] == 0
    assert result["pr_metrics"] == {
        "total_prs": 0,
        "merged_prs": 0,
        "acceptance_rate": 0,
        "avg_time_to_merge": None,
    }


def test_github_partial_results_do_not_log_nested_provider_details(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    sentinel = "provider-controlled-nested-secret"
    tool.g = _NestedProviderFailureGithub(sentinel)
    with capture_logs() as captured_logs:
        result = tool.github_read_repo(action="get_repository_with_stats", repo_name="example/project")

    assert json.loads(result)["actual_open_issues"] is None
    assert sentinel not in result
    assert sentinel not in repr(captured_logs)


@pytest.mark.parametrize("status_code", [401, 403])
def test_github_captured_nested_failure_preserves_partial_result(
    tmp_path: Path,
    status_code: int,
) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    managed_access_token = "managed-access"  # noqa: S105
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials(managed_access_token),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target)
    sentinel = f"provider-controlled-nested-secret-{status_code}"
    tool.authenticate = lambda: _CapturedNestedProviderFailureGithub(status_code, sentinel)

    result = tool.github_read_repo(action="get_repository_with_stats", repo_name="example/project")

    payload = json.loads(result)
    assert payload["full_name"] == "example/project"
    assert payload["actual_open_issues"] is None
    assert sentinel not in result
    assert tool.access_token == managed_access_token


def test_issue_search_decodes_html_escaped_comparison_operators(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    github = _SearchGithub()
    tool.g = github

    result = json.loads(tool.github_read_issues_prs(action="search_issues_and_prs", query="created:&gt;=2026-08-07"))

    assert github.queries == ["created:>=2026-08-07"]
    assert result["query"] == "created:>=2026-08-07"


def test_issue_search_treats_all_state_as_no_state_filter(tmp_path: Path) -> None:
    """GitHub search has no state:all qualifier; sending it silently matches nothing."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    github = _SearchGithub()
    tool.g = github

    tool.github_read_issues_prs(
        action="search_issues_and_prs",
        query="narrowband",
        state="all",
        repo_name="example/project",
    )
    tool.github_read_issues_prs(
        action="search_issues_and_prs",
        query="narrowband",
        state="closed",
        repo_name="example/project",
    )

    assert github.queries == [
        "narrowband repo:example/project",
        "narrowband state:closed repo:example/project",
    ]


def test_update_file_reports_success_without_refetching_commit_details(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    github = _WriteGithub()
    tool.g = github

    result = json.loads(
        tool.github_write_repo(
            action="update_file",
            repo_name="example/project",
            path="notes.txt",
            content="updated notes",
            message="Update notes",
            sha="old-content-sha",
            branch="main",
        ),
    )

    assert github.repo.update_calls == [
        {
            "path": "notes.txt",
            "message": "Update notes",
            "content": b"updated notes",
            "sha": "old-content-sha",
            "branch": "main",
        },
    ]
    assert result == {
        "path": "notes.txt",
        "sha": "content-sha",
        "url": "https://github.example.test/example/project/blob/main/notes.txt",
        "commit": {
            "sha": "commit-sha",
            "message": "Update notes",
            "url": "https://github.example.test/example/project/commit/commit-sha",
        },
    }


def test_delete_file_reports_success_without_refetching_commit_details(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    github = _WriteGithub()
    tool.g = github

    result = json.loads(
        tool.github_write_repo(
            action="delete_file",
            repo_name="example/project",
            path="notes.txt",
            message="Delete notes",
            sha="content-sha",
            branch="main",
        ),
    )

    assert github.repo.delete_calls == [
        {
            "path": "notes.txt",
            "message": "Delete notes",
            "sha": "content-sha",
            "branch": "main",
        },
    ]
    assert result == {
        "message": "File notes.txt deleted successfully",
        "commit": {
            "sha": "commit-sha",
            "message": "Delete notes",
            "url": "https://github.example.test/example/project/commit/commit-sha",
        },
    }


def test_edit_issue_omits_unspecified_fields(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    github = _IssueAndPullGithub()
    tool.g = github

    result = json.loads(
        tool.github_write_issues(
            action="edit_issue",
            repo_name="example/project",
            issue_number=7,
            title="Updated title",
        ),
    )

    assert github.repo.issue.edit_calls == [{"title": "Updated title"}]
    assert result == {"message": "Issue #7 updated."}


def test_edit_issue_rejects_empty_update(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    github = _IssueAndPullGithub()
    tool.g = github

    result = json.loads(tool.github_write_issues(action="edit_issue", repo_name="example/project", issue_number=7))

    assert result == {"error": "Provide a title or body to update issue #7."}
    assert github.repo.issue.edit_calls == []


def test_pull_request_count_falls_back_when_total_count_is_missing(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    github = _IssueAndPullGithub()
    tool.g = github

    result = json.loads(
        tool.github_read_issues_prs(action="get_pull_request_count", repo_name="example/project", state="open"),
    )

    assert result == {"count": 2}
    assert github.repo.pull_calls == [{"state": "open"}]


def test_expired_oauth_credentials_refresh_and_persist_rotation(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool_class = _tool_class()
    target = _worker_target("@alice:example.test")
    oauth_target = _oauth_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("old-access", refresh_token=OLD_REFRESH_TOKEN, expires_at=1.0),
        credentials_manager=manager,
        worker_target=oauth_target,
    )
    refreshed = _oauth_credentials("rotated-access", refresh_token=ROTATED_REFRESH_TOKEN)

    def refresh_credentials(*_args: object, **_kwargs: object) -> dict[str, object]:
        _publish_oauth_credentials(tool._oauth_credential_context(), refreshed)
        return refreshed

    with (
        patch("mindroom.custom_tools.github.refresh_oauth_credentials_blocking", side_effect=refresh_credentials),
        patch("mindroom.custom_tools.github.Github", return_value=_FakeGithub()),
    ):
        tool = tool_class(
            runtime_paths=runtime_paths,
            credentials_manager=manager,
            worker_target=target,
        )
        result = json.loads(tool.github_read_repo(action="list_repositories"))

    stored = load_oauth_credentials_snapshot_sync(tool._oauth_credential_context()).credentials
    assert result == ["example/project"]
    assert stored is not None
    assert stored["token"] == "rotated-access"  # noqa: S105
    assert stored["refresh_token"] == "rotated-refresh"  # noqa: S105


def test_oauth_refresh_works_when_sync_tool_called_on_running_loop(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("oauth-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target)
    tool.authenticate = lambda: _FakeGithub()

    async def call_sync_tool_entrypoint() -> str:
        return tool.github_read_repo(action="list_repositories")

    result = asyncio.run(call_sync_tool_entrypoint())

    assert json.loads(result) == ["example/project"]


def test_terminal_refresh_failure_returns_safe_connection_payload(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool_class = _tool_class()
    target = _worker_target("@alice:example.test")
    leaked_secret = "refresh-secret-that-must-not-leak"  # noqa: S105
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("old-access", refresh_token=leaked_secret, expires_at=1.0),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    logger = _CapturingLogger()

    def reject_refresh(*_args: object, **_kwargs: object) -> None:
        msg = f"OAuth token refresh failed: invalid_grant {leaked_secret}"
        raise OAuthRefreshRejectedError(msg, oauth_error="invalid_grant")

    with (
        patch("mindroom.custom_tools.github.refresh_oauth_credentials_blocking", side_effect=reject_refresh),
        patch("mindroom.custom_tools.github.logger", logger),
    ):
        tool = tool_class(
            runtime_paths=runtime_paths,
            credentials_manager=manager,
            worker_target=target,
        )
        result = tool.github_read_repo(action="list_repositories")

    payload = json.loads(result)
    assert payload["oauth_connection_required"] is True
    assert payload["provider"] == "github"
    assert payload["reason"] == "refresh_rejected"
    assert "session for this agent expired or is no longer valid" in payload["error"]
    assert leaked_secret not in result
    assert leaked_secret not in repr(logger.warning_calls)
    assert tool.access_token is None


def test_transient_refresh_failure_is_retryable_without_reconnect_payload(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool_class = _tool_class()
    target = _worker_target("@alice:example.test")
    oauth_target = _oauth_target("@alice:example.test")
    leaked_detail = "temporary provider failure with secret detail"
    original = _oauth_credentials("old-access", refresh_token=OLD_REFRESH_TOKEN, expires_at=1.0)
    _save_scoped_oauth_credentials(
        "github_oauth",
        original,
        credentials_manager=manager,
        worker_target=oauth_target,
    )

    tool = tool_class(
        runtime_paths=runtime_paths,
        credentials_manager=manager,
        worker_target=target,
    )
    adopted = load_oauth_credentials_snapshot_sync(tool._oauth_credential_context()).credentials
    with (
        patch(
            "mindroom.custom_tools.github.refresh_oauth_credentials_blocking",
            side_effect=OAuthProviderError(leaked_detail, oauth_error="temporarily_unavailable"),
        ),
        pytest.raises(OAuthProviderError) as exc_info,
    ):
        tool.github_read_repo(action="list_repositories")

    assert type(exc_info.value) is OAuthProviderError
    assert str(exc_info.value) == "OAuth credential refresh failed"
    assert leaked_detail not in str(exc_info.value)
    assert "/api/oauth/" not in str(exc_info.value)
    assert load_oauth_credentials_snapshot_sync(tool._oauth_credential_context()).credentials == adopted


def test_revoked_unexpired_oauth_token_returns_connection_payload(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    revoked_token = "revoked-access-that-must-not-leak"  # noqa: S105
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials(revoked_token),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target)
    revoked_client = _RevokedTokenGithub()
    tool.authenticate = lambda: revoked_client

    result = tool.github_read_repo(action="list_repositories")
    payload = json.loads(result)

    assert payload["oauth_connection_required"] is True
    assert payload["provider"] == "github"
    assert payload["reason"] == "access_rejected"
    assert "session for this agent expired or is no longer valid" in payload["error"]
    assert "/api/oauth/github/authorize?connect_token=" in payload["connect_url"]
    assert revoked_token not in result
    assert tool.access_token is None
    assert revoked_client.closed is True


@pytest.mark.parametrize("status_code", [401, 404, 429, 500])
@pytest.mark.parametrize(
    "operation",
    [
        "list_repositories",
        "update_file",
        "delete_file",
        "edit_issue",
        "get_pull_request_count",
        "get_file_content",
    ],
)
def test_github_provider_failures_relay_only_github_message_to_agent(
    tmp_path: Path,
    status_code: int,
    operation: str,
) -> None:
    """GitHub's message reaches the agent, but never the logs, and headers or links reach neither."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("managed-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target)
    sentinel = f"provider-controlled-secret-{operation}-{status_code}"
    github_message = f"GitHub explanation for {operation}"
    tool.authenticate = lambda: _ProviderControlledFailureGithub(status_code, sentinel, github_message)
    mindroom_logger = _CapturingLogger()
    with patch("mindroom.custom_tools.github.logger", mindroom_logger):
        if operation == "list_repositories":
            result = tool.github_read_repo(action="list_repositories")
        elif operation == "update_file":
            result = tool.github_write_repo(
                action="update_file",
                repo_name="example/project",
                path="notes.txt",
                content="body",
                message="Update",
                sha="old-sha",
            )
        elif operation == "delete_file":
            result = tool.github_write_repo(
                action="delete_file",
                repo_name="example/project",
                path="notes.txt",
                message="Delete",
                sha="old-sha",
            )
        elif operation == "edit_issue":
            result = tool.github_write_issues(
                action="edit_issue",
                repo_name="example/project",
                issue_number=7,
                title="Updated",
            )
        elif operation == "get_pull_request_count":
            result = tool.github_read_issues_prs(action="get_pull_request_count", repo_name="example/project")
        else:
            result = tool.github_read_repo(
                action="get_file_content",
                repo_name="example/project",
                path="src/notes.txt",
                ref="feature/notes",
            )

    payload = json.loads(result)
    if status_code == 401:
        assert payload["oauth_connection_required"] is True
        assert payload["reason"] == "access_rejected"
        assert github_message not in result
    else:
        assert set(payload) == {"error"}
        assert payload["error"].startswith(f"GitHub request failed with HTTP {status_code}")
        assert payload["error"].endswith(f". GitHub said: {github_message}")
    captured_logs = (
        repr(mindroom_logger.warning_calls),
        repr(mindroom_logger.exception_calls),
    )
    assert all(sentinel not in output and github_message not in output for output in captured_logs)
    assert sentinel not in result
    expected_tool_name = {
        "list_repositories": "github_read_repo",
        "get_file_content": "github_read_repo",
        "update_file": "github_write_repo",
        "delete_file": "github_write_repo",
        "edit_issue": "github_write_issues",
        "get_pull_request_count": "github_read_issues_prs",
    }[operation]
    assert any(
        kwargs.get("status_code") == status_code and kwargs.get("tool_name") == expected_tool_name
        for _event, kwargs in mindroom_logger.warning_calls
    )


def _create_rejected_pull_request(
    tmp_path: Path,
    github: _RejectedPullRequestGithub,
) -> tuple[str, _CapturingLogger]:
    """Run create_pull_request through the tool and return its result and structured log stream."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    tool.g = github
    mindroom_logger = _CapturingLogger()
    with patch("mindroom.custom_tools.github.logger", mindroom_logger):
        result = tool.github_write_pr(
            action="create_pull_request",
            repo_name="example/project",
            title="Add notes",
            body="Body",
            head="feature",
            base="main",
        )
    return result, mindroom_logger


def test_github_validation_failure_tells_agent_why_github_rejected_the_request(tmp_path: Path) -> None:
    """A bare 422 cannot tell an existing pull request from a bad branch, so GitHub's reason must reach the agent."""
    header_sentinel = "response-header-must-not-reach-agent"
    github = _RejectedPullRequestGithub(
        {
            "message": "Validation Failed",
            "errors": [
                {
                    "resource": "PullRequest",
                    "code": "custom",
                    "message": "A pull request already exists for example:feature.",
                },
                {"resource": "PullRequest", "field": "base", "code": "invalid"},
            ],
            "documentation_url": "https://docs.github.com/rest/pulls/pulls#create-a-pull-request",
        },
        {"x-github-request-id": header_sentinel},
    )

    result, mindroom_logger = _create_rejected_pull_request(tmp_path, github)

    assert json.loads(result) == {
        "error": "GitHub request failed with HTTP 422. GitHub said: Validation Failed; "
        "A pull request already exists for example:feature. (code: custom); field: base, code: invalid",
    }
    assert header_sentinel not in result
    assert "docs.github.com" not in result
    assert mindroom_logger.warning_calls == [
        (
            "github_tool_call_failed",
            {
                "provider_id": "github",
                "tool_name": "github_write_pr",
                "error_type": "GithubException",
                "status_code": 422,
            },
        ),
    ]
    assert mindroom_logger.exception_calls == []


_FAKE_GITHUB_TOKEN = "ghp_" + "a1B2c3D4" * 5
_FAKE_URL_PASSWORD = "hunter2-" + "Zq9" * 6


@pytest.mark.parametrize(
    ("data", "truncated"),
    [
        pytest.param(
            {
                "message": f"GitHub explanation: token {_FAKE_GITHUB_TOKEN} was rejected",
                "errors": [
                    {
                        "code": "custom",
                        "message": f"Push to https://alice:{_FAKE_URL_PASSWORD}@git.example.org/example/project.git failed",
                    },
                ],
            },
            False,
            id="credentials",
        ),
        pytest.param(
            {
                "message": "GitHub explanation\nsecond line\r\n\tthird line",
                "errors": [{"code": "custom", "message": "first entry line\n\nsecond entry line"}],
            },
            False,
            id="multiline",
        ),
        pytest.param(
            # The token starts before the 500-character cap and ends after it.
            {"message": "GitHub explanation " + "word " * 92 + _FAKE_GITHUB_TOKEN + " " + "tail " * 60},
            True,
            id="credential-straddling-cap",
        ),
    ],
)
def test_github_provider_detail_is_redacted_single_line_and_bounded(
    tmp_path: Path,
    data: dict[str, object],
    truncated: bool,
) -> None:
    """GitHub's text reaches the agent only redacted, on one line, within 500 characters, and never in logs."""
    result, mindroom_logger = _create_rejected_pull_request(tmp_path, _RejectedPullRequestGithub(data))

    status_text, detail = json.loads(result)["error"].split(". GitHub said: ", 1)
    assert status_text == "GitHub request failed with HTTP 422"
    assert detail.startswith("GitHub explanation")
    assert len(detail) <= 500
    assert not any(character in detail for character in "\r\n\t")
    assert detail.endswith("... [truncated]") is truncated
    for secret in (_FAKE_GITHUB_TOKEN, _FAKE_URL_PASSWORD):
        assert secret[:12] not in result
    process_logs = (repr(mindroom_logger.warning_calls), repr(mindroom_logger.exception_calls))
    assert all("GitHub explanation" not in output for output in process_logs)
    assert all(
        secret[:12] not in output for output in process_logs for secret in (_FAKE_GITHUB_TOKEN, _FAKE_URL_PASSWORD)
    )


def test_github_provider_message_cannot_spoof_error_status(tmp_path: Path) -> None:
    """GitHub's text follows MindRoom's own status and never triggers OAuth recovery."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("managed-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target)
    sentinel = "provider-controlled-secret-for-spoofing"
    tool.authenticate = lambda: _ProviderControlledFailureGithub(500, sentinel, "Bad credentials: 401 null")

    result = tool.github_read_repo(action="list_repositories")

    assert json.loads(result) == {
        "error": "GitHub request failed with HTTP 500. GitHub said: Bad credentials: 401 null",
    }
    assert sentinel not in result
    assert tool.access_token == "managed-access"  # noqa: S105


@pytest.mark.parametrize(
    ("status_code", "expected_error"),
    [
        (
            404,
            "GitHub request failed with HTTP 404: the requested repository, ref, path, issue, or other resource "
            "does not exist, or this GitHub connection cannot access it. GitHub said: Not Found",
        ),
        (418, "GitHub request failed with HTTP 418. GitHub said: Not Found"),
        (600, "GitHub request failed. GitHub said: Not Found"),
    ],
)
def test_github_provider_failure_reports_status_and_github_message(
    tmp_path: Path,
    status_code: int,
    expected_error: str,
) -> None:
    """Agents need the status to tell a missing path on a ref apart from a broken tool."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("managed-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target)
    sentinel = "provider-controlled-secret-for-status"
    tool.authenticate = lambda: _ProviderControlledFailureGithub(status_code, sentinel, "Not Found")

    wrapped_result = tool.github_read_repo(
        action="get_file_content",
        repo_name="example/project",
        path="src/notes.txt",
        ref="feature/notes",
    )
    owned_result = tool.github_write_issues(
        action="edit_issue",
        repo_name="example/project",
        issue_number=7,
        title="Updated",
    )

    assert json.loads(wrapped_result) == {"error": expected_error}
    assert json.loads(owned_result) == {"error": expected_error}
    assert sentinel not in wrapped_result
    assert sentinel not in owned_result


def test_github_provider_failure_stays_sanitized_when_upstream_logging_is_disabled(tmp_path: Path) -> None:
    """Sanitization cannot depend on the upstream logger emitting an exception record."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("managed-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target)
    sentinel = "provider-controlled-secret-with-logging-disabled"

    with patch.object(
        Requester,
        "requestJson",
        return_value=(
            500,
            {"x-github-request-id": sentinel},
            json.dumps({"message": "Server Error", "documentation_url": f"https://docs.example.org/{sentinel}"}),
        ),
    ):
        result = tool.github_read_repo(action="list_repositories")

    assert json.loads(result) == {"error": "GitHub request failed with HTTP 500. GitHub said: Server Error"}
    assert sentinel not in result


def test_github_retry_failure_stays_sanitized_when_upstream_logging_is_disabled(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Retry-raised provider failures must use the same typed sanitization boundary."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("managed-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target)
    retry = cast("Retry", GithubRetry())
    sentinel = "provider-controlled-retry-secret-with-logging-disabled"
    tool.authenticate = lambda: _RetryProviderFailureGithub(retry, sentinel)

    result = tool.github_read_repo(action="list_repositories")

    assert json.loads(result)["error"].startswith("GitHub request failed with HTTP 403")
    assert sentinel not in result
    assert sentinel not in caplog.text


def test_github_wrapper_preserves_local_validation_error(tmp_path: Path) -> None:
    """Caller-derived validation failures must not be mislabeled as provider failures."""

    class _Branch:
        name = "main"

    class _ValidationRepository:
        @staticmethod
        def get_branches() -> list[_Branch]:
            return [_Branch()]

    class _ValidationGithub:
        @staticmethod
        def get_repo(_repo_name: str) -> _ValidationRepository:
            return _ValidationRepository()

    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("managed-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target)
    tool.authenticate = lambda: _ValidationGithub()

    result = tool.github_write_repo(action="set_default_branch", repo_name="example/project", branch="missing")

    assert json.loads(result) == {"error": "Branch 'missing' does not exist"}


def test_revoked_github_token_requires_reconnect_when_upstream_logging_is_disabled(tmp_path: Path) -> None:
    """Managed 401 recovery cannot depend on the upstream logger emitting a record."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    target = _worker_target("@alice:example.test")
    _save_scoped_oauth_credentials(
        "github_oauth",
        _oauth_credentials("managed-access"),
        credentials_manager=manager,
        worker_target=_oauth_target("@alice:example.test"),
    )
    tool = _build_tool(runtime_paths, manager, target)
    sentinel = "revoked-provider-controlled-secret-with-logging-disabled"

    with patch.object(
        Requester,
        "requestJson",
        return_value=(401, {}, json.dumps({"message": "Bad credentials", "detail": sentinel})),
    ):
        result = tool.github_read_repo(action="list_repositories")

    payload = json.loads(result)
    assert payload["oauth_connection_required"] is True
    assert payload["reason"] == "access_rejected"
    assert sentinel not in result
    assert tool.access_token is None


def test_wrapper_preserves_all_registered_github_function_names(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )

    assert set(tool.functions) == set(builtin_tool_registry().entries["github"].function_names)


def test_github_rejects_unsupported_actions(tmp_path: Path) -> None:
    """All consolidated GitHub tools return explicit JSON errors for unknown actions."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )

    assert json.loads(tool.github_read_repo(action="bogus")) == {
        "error": "Unsupported GitHub repo read action: bogus",
    }
    assert json.loads(tool.github_read_issues_prs(action="bogus")) == {
        "error": "Unsupported GitHub issue/PR read action: bogus",
    }
    assert json.loads(tool.github_write_issues(action="bogus", repo_name="example/project")) == {
        "error": "Unsupported GitHub issue write action: bogus",
    }
    assert json.loads(tool.github_write_pr(action="bogus", repo_name="example/project")) == {
        "error": "Unsupported GitHub PR write action: bogus",
    }
    assert json.loads(tool.github_write_repo(action="bogus")) == {
        "error": "Unsupported GitHub repo write action: bogus",
    }


def test_issue_search_allows_qualifier_only_queries_and_rejects_empty_search(tmp_path: Path) -> None:
    """Qualifier-only issue searches succeed, while searches with neither text nor qualifiers fail."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    github = _SearchGithub()
    tool.g = github

    empty_text_result = json.loads(
        tool.github_read_issues_prs(
            action="search_issues_and_prs",
            query="",
            repo_name="example/project",
            label="bug",
        ),
    )
    none_text_result = json.loads(
        tool.github_read_issues_prs(
            action="search_issues_and_prs",
            repo_name="example/project",
            type_filter="pr",
            state="open",
        ),
    )
    missing_all = json.loads(tool.github_read_issues_prs(action="search_issues_and_prs"))
    only_state_all = json.loads(tool.github_read_issues_prs(action="search_issues_and_prs", query="  ", state="all"))

    assert github.queries == [
        "repo:example/project label:bug",
        "state:open is:pr repo:example/project",
    ]
    assert empty_text_result["query"] == "repo:example/project label:bug"
    assert none_text_result["query"] == "state:open is:pr repo:example/project"
    assert missing_all == {"error": "query is required for search_issues_and_prs"}
    assert only_state_all == {"error": "query is required for search_issues_and_prs"}


def test_code_search_allows_qualifier_only_queries_and_rejects_empty_search(tmp_path: Path) -> None:
    """Qualifier-only code searches succeed, while searches with neither text nor qualifiers fail."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )
    github = _SearchGithub()
    tool.g = github

    result = json.loads(
        tool.github_read_repo(
            action="search_code",
            query="",
            repo_name="example/project",
            filename="Dockerfile",
        ),
    )
    missing_all = json.loads(tool.github_read_repo(action="search_code"))

    assert github.code_queries == ["repo:example/project filename:Dockerfile"]
    assert result["query"] == "repo:example/project filename:Dockerfile"
    assert missing_all == {"error": "query is required for search_code"}


def test_get_pull_requests_honors_page_and_per_page(tmp_path: Path) -> None:
    """get_pull_requests slices pull requests by page and per_page without over-iterating."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = _save_client_config(runtime_paths)
    tool = _build_tool(
        runtime_paths,
        manager,
        _worker_target("@alice:example.test"),
        access_token=MANUAL_ACCESS_TOKEN,
    )

    @dataclass(frozen=True)
    class _FakeUser:
        login: str

    @dataclass(frozen=True)
    class _FakePull:
        number: int
        title: str
        user: _FakeUser
        created_at: datetime
        updated_at: datetime | None
        state: str
        html_url: str

    pulls_data = [
        _FakePull(
            number=idx,
            title=f"PR #{idx}",
            user=_FakeUser(login="alice"),
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
            updated_at=datetime(2026, 1, 2, tzinfo=UTC),
            state="open",
            html_url=f"https://github.com/example/project/pull/{idx}",
        )
        for idx in range(1, 26)
    ]

    class _TrackingPulls:
        def __init__(self) -> None:
            self.yielded = 0

        def __iter__(self) -> Iterator[_FakePull]:
            for pr in pulls_data:
                self.yielded += 1
                yield pr

    tracking_pulls: list[_TrackingPulls] = []

    class _PaginatedPullsRepo:
        def get_pulls(self, *, state: str, sort: str, direction: str) -> _TrackingPulls:
            assert state == "open"
            assert sort == "created"
            assert direction == "desc"
            stream = _TrackingPulls()
            tracking_pulls.append(stream)
            return stream

    class _PaginatedPullsGithub:
        def __init__(self) -> None:
            self.repo_calls = 0

        def get_repo(self, repo_name: str) -> _PaginatedPullsRepo:
            assert repo_name == "example/project"
            self.repo_calls += 1
            return _PaginatedPullsRepo()

    github = _PaginatedPullsGithub()
    tool.g = cast("Github", github)

    page_one = json.loads(
        tool.github_read_issues_prs(action="get_pull_requests", repo_name="example/project", page=1, per_page=10),
    )
    page_two = json.loads(
        tool.github_read_issues_prs(action="get_pull_requests", repo_name="example/project", page=2, per_page=10),
    )
    page_three = json.loads(
        tool.github_read_issues_prs(action="get_pull_requests", repo_name="example/project", page=3, per_page=10),
    )
    page_four = json.loads(
        tool.github_read_issues_prs(action="get_pull_requests", repo_name="example/project", page=4, per_page=10),
    )
    clamped_page = json.loads(
        tool.github_read_issues_prs(action="get_pull_requests", repo_name="example/project", page=0, per_page=10),
    )
    empty_per_page = json.loads(
        tool.github_read_issues_prs(action="get_pull_requests", repo_name="example/project", page=2, per_page=0),
    )

    assert [pr["number"] for pr in page_one] == list(range(1, 11))
    assert [pr["number"] for pr in page_two] == list(range(11, 21))
    assert [pr["number"] for pr in page_three] == list(range(21, 26))
    assert page_four == []
    assert [pr["number"] for pr in clamped_page] == list(range(1, 11))
    assert empty_per_page == []
    assert tracking_pulls[0].yielded == 10
    assert tracking_pulls[1].yielded == 20
    assert github.repo_calls == 5
