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
    _assert_probe_passes(
        tmp_path,
        pytestconfig,
        monkeypatch,
        """\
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
            """,
    )


@pytest.mark.timeout(120)
def test_named_logger_state_does_not_leak(
    tmp_path: Path,
    pytestconfig: pytest.Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restore named logging state without removing import-time filters or handlers."""
    _assert_probe_passes(
        tmp_path,
        pytestconfig,
        monkeypatch,
        """\
            import logging

            httpx_logger = logging.getLogger("httpx")
            httpx_logger.setLevel(logging.INFO)
            logging.disable(logging.DEBUG)
            handler = logging.NullHandler()

            def test_mutate_logging():
                from mindroom import logging_config  # Registers the uvicorn.access filter once.

                httpx_logger.setLevel(logging.WARNING)
                httpx_logger.propagate = False
                logging.disable(logging.ERROR)
                assert not httpx_logger.isEnabledFor(logging.INFO)
                httpx_logger.disabled = True

                new_logger = logging.getLogger("mindroom.test_new_logger")
                new_logger.setLevel(logging.ERROR)
                new_logger.disabled = True
                new_logger.propagate = False
                new_logger.addHandler(handler)

            def test_logging_restored(caplog):
                assert (httpx_logger.level, httpx_logger.disabled, httpx_logger.propagate) == (logging.INFO, False, True)
                assert logging.root.manager.disable == logging.DEBUG
                assert httpx_logger.isEnabledFor(logging.INFO)

                new_logger = logging.getLogger("mindroom.test_new_logger")
                assert (new_logger.level, new_logger.disabled, new_logger.propagate) == (logging.NOTSET, False, True)
                assert handler in new_logger.handlers

                with caplog.at_level(logging.INFO):
                    logging.getLogger("uvicorn.access").info('client - "GET /health?probe=1 HTTP/1.1" 200')
                assert 'client - "GET /health HTTP/1.1" 200' in caplog.messages
            """,
    )


def _assert_probe_passes(
    tmp_path: Path,
    pytestconfig: pytest.Config,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    probe = tmp_path / "test_isolation_probe.py"
    probe.write_text(dedent(source), encoding="utf-8")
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
