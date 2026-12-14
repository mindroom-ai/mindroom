"""The deny-default profile for local macOS shell commands."""

from __future__ import annotations

import json
import subprocess
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = ["probe", "profile"]

_EXECUTABLE = "/usr/bin/sandbox-exec"
_SYSTEM = (
    "/System",
    "/usr",
    "/usr/local",
    "/bin",
    "/sbin",
    "/opt/homebrew",
    "/nix",
    "/Library/Frameworks",
    "/Library/Developer",
    "/Library/Apple",
    "/private/etc",
    "/private/var/select",
    "/private/var/db/timezone",
    "/private/var/db/dyld",
)
_DEVICES = ("/dev/null", "/dev/zero", "/dev/tty", "/dev/dtracehelper", "/dev/fd")
_BASE = """(version 1)
(deny default)
(allow process-exec process-fork)
(allow signal (target same-sandbox))
(allow sysctl-read file-read-metadata)
(allow file-read* (literal "/"))
(allow mach-lookup (global-name "com.apple.system.logger"))"""


def _filter(path: Path, kind: str = "subpath") -> str:
    text = str(path.resolve())
    if any(ord(char) < 32 or 127 <= ord(char) < 160 for char in text):
        msg = "Seatbelt paths may not contain control characters"
        raise ValueError(msg)
    # SBPL accepts quoted strings with escaped quotes and backslashes. Preserve non-ASCII paths.
    return f"({kind} {json.dumps(text, ensure_ascii=False)})"


def _files(operation: str, paths: Iterable[Path], *, kind: str = "subpath") -> str:
    filters = " ".join(_filter(path, kind) for path in paths)
    return f"({operation} {filters})" if filters else ""


def profile(
    *,
    mounts: Iterable[tuple[Path, bool]],
    hidden: tuple[Path, ...],
    deny: tuple[Path, ...],
    temp: Path,
    network: str,
    certs: Iterable[Path],
    broker_port: int | None,
) -> str:
    """Hide host trees from system reads, reopen only granted leaves, and keep nested secrets denied."""
    mounts = tuple(mounts)
    rules = [
        _BASE,
        _files("allow file-read*", map(Path, _SYSTEM)),
        _files("allow file-read* file-write*", map(Path, _DEVICES)),
        _files("allow file-read*", map(Path, ("/dev/random", "/dev/urandom")), kind="literal"),
        _files("deny file-read* file-write*", (*hidden, *deny)),
        _files("allow file-read* file-write*", [temp]),
        _files("allow file-read*", certs, kind="literal"),
    ]
    for path, writable in mounts:
        rules.append(_files("allow file-read* file-write*" if writable else "allow file-read*", [path]))
        if not writable:
            rules.append(_files("deny file-write*", [path]))
    nested = (secret for secret in deny if any(secret.resolve().is_relative_to(path.resolve()) for path, _ in mounts))
    rules.append(_files("deny file-read* file-write*", nested))
    if network == "broker_only":
        rules.append(f'(allow network-outbound (remote tcp "localhost:{broker_port}"))')
    elif network == "full":
        rules.extend(
            [
                "(allow network-outbound (remote ip))",
                '(allow network-outbound (literal "/private/var/run/mDNSResponder"))',
                '(allow network-bind network-inbound (local ip "localhost:*"))',
                '(allow mach-lookup (global-name "com.apple.mDNSResponder" '
                '"com.apple.SystemConfiguration.DNSConfiguration" "com.apple.trustd" "com.apple.trustd.agent"))',
            ],
        )
    return "\n".join(filter(None, rules))


@cache
def probe() -> str:
    """Prove the absolute launcher can apply a deny-default profile."""
    result = subprocess.run(
        [_EXECUTABLE, "-p", f'{_BASE}\n(allow file-read* (subpath "/usr") (subpath "/System"))', "/usr/bin/true"],
        env={},
        cwd="/",
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=5,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip() or f"exit {result.returncode}")
    return _EXECUTABLE
