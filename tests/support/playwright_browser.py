"""Reusable Chromium processes for tests that don't exercise browser startup or persistence."""

from __future__ import annotations

import asyncio
import os
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import Context
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio
from playwright._impl.transport import PipeTransport
from playwright.async_api import async_playwright

from mindroom.browser.destination_proxy import RELAY_ONLY_PROXY_BYPASS
from mindroom.browser.page_snapshot import give_chromium_a_short_tmpdir
from mindroom.desktop.local_browser_runtime import start_local_playwright
from scripts.testing.pytest_probe import ignore_harness_spawns

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from playwright.async_api import Browser, BrowserContext


@pytest.fixture
def playwright_driver_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exempt the bundled Node driver's spawn, not the Playwright reader or its callbacks."""
    connect = PipeTransport.connect

    async def connect_driver(transport: PipeTransport) -> None:
        if "PLAYWRIGHT_NODEJS_PATH" in os.environ:
            await connect(transport)
        else:
            with ignore_harness_spawns():
                await connect(transport)

    monkeypatch.setattr(PipeTransport, "connect", connect_driver)


@asynccontextmanager
async def _launch_chromium(
    executable_path: str,
    args: tuple[str, ...],
    chromium_sandbox: bool,
    block_background_network: bool,
) -> AsyncIterator[Browser]:
    launch_options: dict[str, Any] = {}
    if block_background_network:
        # Per-test contexts override this; Chromium's own requests must fail closed at the process level.
        launch_options["proxy"] = {"server": "http://127.0.0.1:1", "bypass": RELAY_ONLY_PROXY_BYPASS}
    give_chromium_a_short_tmpdir(launch_options)
    playwright = await start_local_playwright(async_playwright())
    try:
        browser = await playwright.chromium.launch(
            executable_path=executable_path,
            args=args,
            headless=True,
            chromium_sandbox=chromium_sandbox,
            **launch_options,
        )
        try:
            yield browser
        finally:
            if browser.is_connected():
                await browser.close()
    finally:
        await playwright.stop()


class SharedChromium:
    """One browser per launch configuration on the module's event loop, with isolated contexts."""

    def __init__(self, lifetime: AsyncExitStack) -> None:
        self._lifetime = lifetime
        self._browsers: dict[tuple[str, tuple[str, ...], bool, bool], tuple[Browser, AsyncExitStack]] = {}

    @asynccontextmanager
    async def context(
        self,
        executable_path: str,
        *,
        args: Sequence[str] = (),
        chromium_sandbox: bool = False,
        **options: Any,  # noqa: ANN401 - Playwright's context options
    ) -> AsyncIterator[BrowserContext]:
        """Open and close a fresh context, retiring the browser if context setup or cleanup fails."""
        # Tests without a context proxy still need a direct browser.
        key = (executable_path, tuple(args), chromium_sandbox, options.get("proxy") is not None)
        cached = self._browsers.get(key)
        if cached is None or not cached[0].is_connected():
            if cached is not None:
                del self._browsers[key]
                await cached[1].aclose()
            # Keep ownership here until startup returns, even if cancellation arrives just after task completion.
            async with AsyncExitStack() as startup:
                # The driver's long-lived reader must not inherit the first test's request/input context.
                browser = await asyncio.create_task(
                    startup.enter_async_context(_launch_chromium(*key)),
                    context=Context(),
                )
                process = startup.pop_all()
            self._lifetime.push_async_callback(process.aclose)
            self._browsers[key] = (browser, process)
        else:
            browser, process = cached
        try:
            context = await browser.new_context(**options)
        except BaseException:
            await process.aclose()
            raise
        try:
            yield context
        finally:
            if browser.is_connected():
                try:
                    await context.close()
                except BaseException:
                    await process.aclose()
                    raise

    def profile_manager(self, test_scope: AsyncExitStack) -> SimpleNamespace:
        """Replace only persistent-profile creation; keep the provider's real context and per-test proxy."""
        contexts = AsyncExitStack()
        test_scope.push_async_callback(contexts.aclose)

        async def launch_persistent_context(
            *,
            headless: bool,
            user_data_dir: str,
            env: dict[str, str] | None = None,
            **options: Any,  # noqa: ANN401 - Playwright's context options
        ) -> BrowserContext:
            # Tests of headed mode, process environment, and on-disk profile behavior must use a real launch.
            assert headless, user_data_dir
            # The ordinary launch helper handles the short TMPDIR case itself.
            assert env is None or env.get("TMPDIR") == "/tmp"  # noqa: S108 - same short path as the launch helper
            return await contexts.enter_async_context(self.context(**options))

        async def start() -> SimpleNamespace:
            return SimpleNamespace(
                chromium=SimpleNamespace(launch_persistent_context=launch_persistent_context),
                stop=contexts.aclose,
            )

        return SimpleNamespace(start=start)


@pytest_asyncio.fixture(name="shared_chromium", scope="module", loop_scope="module")
async def shared_chromium_fixture() -> AsyncIterator[SharedChromium]:
    """Keep browsers on the same loop as the consuming tests and always close them at module teardown."""
    async with AsyncExitStack() as lifetime:
        yield SharedChromium(lifetime)


@pytest_asyncio.fixture(loop_scope="module")
async def reuse_chromium_profiles(
    shared_chromium: SharedChromium,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[None]:
    """Give local and host browser providers real per-test contexts on a shared binary."""
    async with AsyncExitStack() as contexts:

        def manager() -> SimpleNamespace:
            return shared_chromium.profile_manager(contexts)

        monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", manager)
        monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", manager)
        yield
