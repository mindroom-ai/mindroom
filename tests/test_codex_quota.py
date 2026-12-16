"""Private quota history survives restart without affecting provider grants."""

from __future__ import annotations

import errno
import stat
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.providers.openai.codex_auth import codex_login_owner, delete_codex_auth, user_codex_home, write_codex_auth
from mindroom.usage import codex_quota, limit_store
from mindroom.usage.codex_quota import read_codex_quota
from mindroom.usage.limit_store import format_utc_iso, normalize_codex_scope_key
from tests.providers.openai_family_support import unsigned_jwt
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

_USER = "@fictional:example.org"
_NOW = datetime(2026, 11, 23, 20, 0, 0, tzinfo=UTC)


@pytest.fixture
def signed_in_quota(tmp_path: Path) -> tuple[RuntimePaths, Path, str]:
    """Create a managed test login with a clean observation store."""
    limit_store._clear()
    paths = test_runtime_paths(tmp_path)
    home = user_codex_home(paths.storage_root, _USER, "work")
    manager = get_runtime_credentials_manager(paths)
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
        credentials_manager=manager,
    )
    scope = normalize_codex_scope_key(home, codex_login_owner(codex_home=home, credentials_manager=manager))
    return paths, home, scope


def test_private_quota_history_preserves_window_times_and_bounds_checkpoint(
    signed_in_quota: tuple[RuntimePaths, Path, str],
) -> None:
    """Partial updates do not move the other window, and a checkpoint is neither a reading nor a grant."""
    paths, home, scope = signed_in_quota
    now = _NOW
    weekly_seen = now - timedelta(hours=2)
    old_reset = now - timedelta(hours=3)
    new_reset = now + timedelta(hours=2)

    def header(slot: str, percent: int, observed: datetime, reset: datetime) -> None:
        limit_store.record_codex_headers(
            scope,
            {f"x-codex-{slot}-used-percent": percent, f"x-codex-{slot}-reset-at": reset.timestamp()},
            now=observed,
        )

    header("primary", 1, now - timedelta(days=8), now - timedelta(days=7))
    header("primary", 80, now - timedelta(hours=5), old_reset)
    header("primary", 90, now - timedelta(hours=4), old_reset)
    header("primary", 10, now - timedelta(hours=3), new_reset)
    header("secondary", 50, weekly_seen, now + timedelta(minutes=1))
    for minutes, percent in ((50, 15), (35, 16), (15, 18), (0, 21)):
        header("primary", percent, now - timedelta(minutes=minutes), new_reset)
    quota = read_codex_quota(paths, _USER, "work", now, checkpoint=True)
    assert quota.limits_observed_at == format_utc_iso(weekly_seen)
    assert quota.stale is True
    assert [p.used_percent for p in quota.history if p.id == "five_hour"] == [80, 18, 21]
    assert {p.resets_at for p in quota.history if p.id == "five_hour"} == {
        format_utc_iso(old_reset),
        format_utc_iso(new_reset),
    }
    [weekly] = [p for p in quota.history if p.id == "seven_day"]
    assert weekly.observed_at == format_utc_iso(weekly_seen)
    later = read_codex_quota(paths, _USER, "work", now + timedelta(minutes=2), checkpoint=True)
    assert [w.id for w in later.windows] == ["five_hour"]
    assert later.limits_observed_at == format_utc_iso(now)
    assert later.stale is False
    assert later.history == quota.history

    checkpoint = home / "quota-history.json"
    assert stat.S_IMODE(checkpoint.stat().st_mode) == 0o600
    limit_store._clear()
    assert read_codex_quota(paths, _USER, "work", now, checkpoint=True).windows == ()
    assert read_codex_quota(paths, _USER, "work", now, checkpoint=True).history != ()
    checkpoint.write_bytes(b"not a quota checkpoint")
    assert read_codex_quota(paths, _USER, "work", now, checkpoint=True).history == ()
    header("primary", 23, now, new_reset)
    assert read_codex_quota(paths, _USER, "work", now, checkpoint=True).history != ()
    delete_codex_auth(home)
    assert read_codex_quota(paths, _USER, "work", now, checkpoint=True).history == ()


def test_private_quota_history_preserves_unreadable_checkpoint(
    signed_in_quota: tuple[RuntimePaths, Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient checkpoint read failure must not overwrite good history after restart."""
    paths, home, scope = signed_in_quota

    def observe(used: int, at: datetime) -> None:
        limit_store.record_codex_headers(
            scope,
            {"x-codex-primary-used-percent": used, "x-codex-primary-reset-at": (_NOW + timedelta(hours=1)).timestamp()},
            now=at,
        )

    def unreadable(_directory: int, _name: str) -> int:
        msg = "Simulated checkpoint read failure"
        raise PermissionError(errno.EACCES, msg)

    observe(25, _NOW - timedelta(hours=1))
    read_codex_quota(paths, _USER, "work", _NOW, checkpoint=True)
    checkpoint = home / "quota-history.json"
    saved = checkpoint.read_bytes()
    limit_store._clear()
    observe(31, _NOW)
    with monkeypatch.context() as patch:
        patch.setattr(codex_quota, "open_regular_file_at", unreadable)
        quota = read_codex_quota(paths, _USER, "work", _NOW, checkpoint=True)
        assert [point.used_percent for point in quota.history] == [31]
        assert checkpoint.read_bytes() == saved

    recovered = read_codex_quota(paths, _USER, "work", _NOW, checkpoint=True)
    assert [point.used_percent for point in recovered.history] == [25, 31]
