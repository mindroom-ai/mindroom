"""Hidden device-local login commands for the disabled Google AI Ultra prototype."""

from __future__ import annotations

import secrets
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Literal
from urllib.parse import parse_qs

import typer

from mindroom.cli.config import activate_cli_runtime, load_config_quiet
from mindroom.llm.errors import ProviderError
from mindroom.providers.gemini.ultra_registration import PartnerUnavailableError, require_partner

if TYPE_CHECKING:
    from collections.abc import Callable

app = typer.Typer(help="Manage the local Google AI Ultra login.")


def _authorize(url: Callable[[str, str], str]) -> tuple[str, str]:
    state = secrets.token_urlsafe(32)
    callback = "/oauth/callback"
    code: str | None = None
    done = False

    class Handler(BaseHTTPRequestHandler):
        """Receive one state-matched callback without logging its URL."""

        def setup(self) -> None:
            self.request.settimeout(3)
            super().setup()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - Base class parameter name.
            """Keep callback URLs and their one-time codes out of terminal logs."""

        def do_GET(self) -> None:
            nonlocal code, done
            path, _, query = self.path.partition("?")
            params = parse_qs(query)
            states = params.get("state", [])
            valid = path == callback and len(states) == 1 and secrets.compare_digest(states[0].encode(), state.encode())
            if valid:
                codes = params.get("code", [])
                code = codes[0] if len(codes) == 1 and "error" not in params else None
                done = True
            self.send_response(200 if valid else 400)
            self.send_header("Content-Type", "text/plain; charset=UTF-8")
            self.end_headers()
            self.wfile.write(b"Return to MindRoom to check sign-in." if valid else b"Invalid sign-in callback.")

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.timeout = 1
        redirect = f"http://127.0.0.1:{server.server_port}{callback}"
        deadline = time.monotonic() + 120
        if webbrowser.open(url(redirect, state)):
            while not done and time.monotonic() < deadline:
                server.handle_request()
    if not code:
        msg = "Google AI Ultra sign-in was cancelled, refused, or timed out."
        raise ValueError(msg)
    return code, redirect


def _run(action: Literal["login", "status", "logout"]) -> None:
    try:
        require_partner()
        from mindroom.providers.gemini.ultra_auth import OwnerLogin  # noqa: PLC0415 - only after registration

        paths = activate_cli_runtime()
        owner = OwnerLogin.open(load_config_quiet(paths), paths)
        if action == "login":
            typer.echo(
                "Google AI Ultra uses Google's unpaid-service data terms: https://ai.google.dev/gemini-api/terms",
            )
            typer.confirm("Continue with local sign-in?", abort=True)
            owner.login(_authorize)
            typer.echo("Signed in locally.")
        elif action == "status":
            typer.echo(owner.status())
        else:
            owner.logout()
            typer.echo("Local sign-in removed.")
    except (PartnerUnavailableError, ProviderError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    except (OSError, ValueError):
        typer.echo("Google AI Ultra could not complete the local operation.", err=True)
        raise typer.Exit(1) from None


@app.command("login")
def _login() -> None:
    """Open the browser for device-local sign-in."""
    _run("login")


@app.command("status")
def _status() -> None:
    """Check local sign-in without contacting Google."""
    _run("status")


@app.command("logout")
def _logout() -> None:
    """Remove the local grant and device key."""
    _run("logout")


__all__ = ["app"]
