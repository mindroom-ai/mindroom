"""Startup behavior of the packaged desktop helper."""

from __future__ import annotations

import logging
import os
import sys
from typing import TYPE_CHECKING

import certifi
import pytest

from mindroom.constants import resolve_runtime_paths
from mindroom.desktop import native_entry, native_host

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("override", [None, "SSL_CERT_FILE", "SSL_CERT_DIR"])
def test_entry_configures_bundled_trust_only_for_frozen_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    frozen: bool,
    override: str | None,
) -> None:
    """Packaged HTTPS gets trusted roots while explicit trust settings remain authoritative."""
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(sys, "argv", ["helper", "--config", str(tmp_path / "config.yaml")])
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.setenv(name, "unused")
        monkeypatch.delenv(name)
    if override:
        monkeypatch.setenv(override, "custom-trust")
    observed: dict[str, str | None] = {}

    async def serve(*_args: object, **_kwargs: object) -> None:
        observed.update({name: os.environ.get(name) for name in ("SSL_CERT_FILE", "SSL_CERT_DIR")})

    monkeypatch.setattr(native_host, "run_native_stdio", serve)
    native_entry._main()

    expected_file = "custom-trust" if override == "SSL_CERT_FILE" else None
    if frozen and override is None:
        expected_file = certifi.where()
    assert observed == {
        "SSL_CERT_FILE": expected_file,
        "SSL_CERT_DIR": "custom-trust" if override == "SSL_CERT_DIR" else None,
    }


@pytest.mark.asyncio
async def test_native_stdio_scrubs_nio_logs_before_serving(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Matrix diagnostics are scrubbed on stderr before the helper can start syncing."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    nio_logger = logging.getLogger("nio.crypto.log")
    monkeypatch.setattr(nio_logger, "handlers", [logging.StreamHandler(sys.stderr)])

    async def serve(_host: native_host._NativeDesktopHost, *, input_stream: BinaryIO, output_stream: BinaryIO) -> None:
        assert input_stream is sys.stdin.buffer
        nio_logger.error("Error validating decrypted Olm event: %s", "synthetic canary")
        output_stream.write(b'{"type":"status"}\n')

    monkeypatch.setattr(native_host, "_serve_native_stream", serve)
    with monkeypatch.context() as streams:
        streams.setattr(sys, "stdout", sys.stdout)
        await native_host.run_native_stdio(paths, helper_version="test")

    captured = capsys.readouterr()
    assert captured.out == '{"type":"status"}\n'
    assert captured.err == "Invalid decrypted Olm payload\n"
