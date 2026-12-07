"""Regression tests for shared pytest fixture teardown."""

from __future__ import annotations

import subprocess
import sys
from textwrap import dedent
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.timeout(120)
def test_reply_authorization_bypass_does_not_leak(
    tmp_path: Path,
    pytestconfig: pytest.Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the teardown between two tests in one process, even when the suite runs with xdist."""
    probe = tmp_path / "test_reply_bypass_probe.py"
    probe.write_text(
        dedent("""\
            import pytest

            from mindroom import authorization

            real_check = authorization._responder_reply_authorization

            def test_bypassed(monkeypatch):
                assert authorization._responder_reply_authorization is not real_check
                monkeypatch.setattr(
                    authorization, "_responder_reply_authorization",
                    lambda *args, **kwargs: authorization._ReplyAuthorizationDecision.PENDING,
                )

            @pytest.mark.usefixtures("enforce_turn_authorization")
            def test_enforced():
                assert authorization._responder_reply_authorization is real_check
            """),
        encoding="utf-8",
    )
    # The parent run's selection (e.g. -k fixture_isolation) need not match either probe test.
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    pytest_args = [
        "-c",
        "pyproject.toml",
        "-n",
        "0",
        "--no-cov",
        "-p",
        "no:cacheprovider",
        "-p",
        "tests.conftest",
        str(probe),
    ]
    result = subprocess.run(
        [sys.executable, "-m", "pytest", *pytest_args],
        cwd=pytestconfig.rootpath,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.OK, output
    assert "2 passed" in result.stdout, output
