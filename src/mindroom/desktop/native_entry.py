"""Executable entry point for the packaged native desktop helper and Native Messaging host."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.desktop.native_messaging_framing import MINDROOM_BROWSER_EXTENSION_ID
from mindroom.desktop.native_messaging_shim import run_native_messaging_shim

if TYPE_CHECKING:
    from collections.abc import Sequence

_EXPECTED_EXTENSION_ORIGIN = f"chrome-extension://{MINDROOM_BROWSER_EXTENSION_ID}/"


def _dispatch_native_messaging_argv(argv: Sequence[str]) -> int | None:
    """Handle Chrome Native Messaging or ``--native-messaging-host`` launches before heavy imports.

    Returns an exit code if ``argv`` requested Native Messaging shim mode, or ``None`` to continue
    into the full desktop helper host.
    """
    extension_origins = [arg for arg in argv if arg.startswith("chrome-extension://")]
    if extension_origins:
        if len(extension_origins) != 1 or extension_origins[0] != _EXPECTED_EXTENSION_ORIGIN:
            sys.stderr.write(
                f"Refused unrecognized browser extension origin; expected {_EXPECTED_EXTENSION_ORIGIN}.\n",
            )
            return 1
        return run_native_messaging_shim()

    if "--native-messaging-host" in argv:
        parser = argparse.ArgumentParser(prog="MindRoom Desktop Helper")
        parser.add_argument("--native-messaging-host", action="store_true", required=True)
        parser.add_argument("--socket-path", type=Path, default=None)
        parsed = parser.parse_args(list(argv))
        return run_native_messaging_shim(socket_path=parsed.socket_path)

    return None


def _main(argv: Sequence[str] | None = None) -> None:
    """Resolve explicit runtime paths and serve the parent app or browser extension shim."""
    args = list(sys.argv[1:] if argv is None else argv)
    shim_exit_code = _dispatch_native_messaging_argv(args)
    if shim_exit_code is not None:
        sys.exit(shim_exit_code)

    from mindroom.constants import resolve_runtime_paths  # noqa: PLC0415
    from mindroom.desktop.native_host import run_native_stdio  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog="MindRoom Desktop Helper")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--storage-path", type=Path)
    arguments = parser.parse_args(args)
    if getattr(sys, "frozen", False) and not any(name in os.environ for name in ("SSL_CERT_FILE", "SSL_CERT_DIR")):
        # Frozen OpenSSL may retain the build machine's absent CA path. Use the
        # shipped roots, preserving explicit trust configuration and verification.
        from certifi import where  # noqa: PLC0415 - Only the packaged helper needs this fallback.

        os.environ["SSL_CERT_FILE"] = where()
    try:
        helper_version = version("mindroom")
    except PackageNotFoundError:
        helper_version = "development"
    runtime_paths = resolve_runtime_paths(config_path=arguments.config, storage_path=arguments.storage_path)
    asyncio.run(run_native_stdio(runtime_paths, helper_version=helper_version))


if __name__ == "__main__":
    _main()
