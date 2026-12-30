import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ModelAccounts } from "./ModelAccounts";
import { ModelAccountsPanel, useModelAccounts } from "./ModelAccountsPanel";
import { setSignedInUser } from "./request";
import type {
  ModelAccount,
  ModelAccountChallenge,
  ModelAccountsResponse,
  ModelAccountUsage,
  SharedModelAccount,
} from "./types";

const path = "/api/connections/model-accounts";
const verificationUrl = "https://auth.openai.com/codex/device";
const code = "ABCD-EFGH";
const disconnected: ModelAccount = {
  provider: "codex",
  display_name: "Codex (ChatGPT)",
  models: ["Sol", "Astra"],
  connected: false,
  has_credentials: false,
  plan_type: null,
  challenge: null,
};
const connected: ModelAccount = {
  ...disconnected,
  connected: true,
  has_credentials: true,
  plan_type: "pro",
};
const pending = (expiresIn = 900): ModelAccountChallenge => ({
  login_id: "login-1",
  verification_url: verificationUrl,
  user_code: code,
  expires_at: Date.now() / 1000 + expiresIn,
  status: "pending",
  error: null,
});
const json = <A extends ModelAccount>(
  value: ModelAccountsResponse<A> | ModelAccountChallenge,
) => new Response(JSON.stringify(value));
function deferredResponse() {
  let resolve!: (response: Response) => void;
  const promise = new Promise<Response>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}
const requests = () =>
  vi.mocked(fetch).mock.calls.filter(([url]) => url === path);
const refreshPath = `${path}/codex/refresh`;
const refreshes = () =>
  vi.mocked(fetch).mock.calls.filter(([url]) => url === refreshPath);
const button = (name: string) => screen.getByRole("button", { name });
const click = (name: string) => act(async () => fireEvent.click(button(name)));
const advance = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));
const show = (shared = false) =>
  act(async () =>
    render(shared ? <ModelAccounts /> : <PersonalSection active />),
  );

let account: ModelAccount | null;
let read: () => Response | Promise<Response>;
let refresh: (force: boolean) => Response | Promise<Response>;
let usage: ModelAccountUsage[];
const writeText = vi.fn<(text: string) => Promise<void>>();

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal(
    "navigator",
    Object.assign(Object.create(navigator), { clipboard: { writeText } }),
  );
  writeText.mockReset().mockResolvedValue(undefined);
  account = disconnected;
  usage = [];
  read = () => json({ accounts: account ? [account] : [] });
  refresh = () => new Response(null, { status: 405 });
  vi.mocked(fetch).mockImplementation(async (url, options) => {
    if (options?.method === "GET" && url === path) return read();
    if (url === `${path}/codex/usage`)
      return new Response(JSON.stringify(usage));
    if (url === refreshPath) {
      expect(options?.method).toBe("POST");
      return refresh(JSON.parse(String(options?.body)).force);
    }
    expect(options).toMatchObject({ method: "POST", body: "{}" });
    switch (url) {
      case `${path}/codex/connect`: {
        const challenge = pending();
        account = { ...account!, challenge };
        return json(challenge);
      }
      case `${path}/codex/cancel`:
        account =
          account && (account.models.length || account.has_credentials)
            ? { ...account, challenge: null }
            : null;
        return new Response(null, { status: 204 });
      case `${path}/codex/disconnect`:
        account = account?.models.length
          ? { ...disconnected, models: account.models }
          : null;
        return new Response(null, { status: 204 });
      default:
        throw new Error(`Unexpected request: ${url}`);
    }
  });
});

afterEach(() => {
  cleanup();
  window.location.hash = "";
  vi.unstubAllGlobals();
  vi.useRealTimers();
  setSignedInUser(null);
});

it("shows an empty state when there are no user-scoped model accounts", async () => {
  account = null;
  await show();
  expect(requests()).toHaveLength(1);
  expect(screen.getByRole("status")).toHaveTextContent(
    "No personal model accounts",
  );
});

// The workspace keeps the list owner mounted while the rows unmount.
function PersonalSection({ active }: { active: boolean }) {
  const state = useModelAccounts();
  return active && <ModelAccountsPanel state={state} />;
}

const personalModels = (active = true) => (
  <>
    <h1>Model accounts</h1>
    <PersonalSection active={active} />
  </>
);

it("leaves the section heading to the workspace and keeps usage on demand", async () => {
  await act(async () => render(personalModels()));
  expect(screen.getByRole("heading", { name: "Model accounts" })).toBeVisible();
  expect(
    screen.getByRole("group", { name: disconnected.display_name }),
  ).toBeVisible();
  expect(button("Show usage")).toBeEnabled();
  expect(fetch).toHaveBeenCalledTimes(1);
});

it("restores a device code on re-entry after leaving during the connect response", async () => {
  const { rerender } = await act(async () => render(personalModels()));
  const server = vi.mocked(fetch).getMockImplementation()!;
  vi.mocked(fetch).mockImplementationOnce(async (...args) => {
    await server(...args); // The server starts sign-in, but the reply hasn't arrived.
    return new Promise(() => {});
  });
  await click("Connect Codex");
  const [, request] = vi.mocked(fetch).mock.lastCall!;
  await act(async () => rerender(personalModels(false)));
  expect(request?.signal?.aborted).toBe(true);
  await act(async () => rerender(personalModels()));
  expect(screen.getByText(code)).toBeVisible();
});

it("clears a failed list read when reopening the embedded section succeeds", async () => {
  const { rerender } = await act(async () => render(personalModels()));
  await act(async () => rerender(personalModels(false)));
  const originalRead = read;
  read = () => new Response(null, { status: 503 });
  await act(async () => rerender(personalModels()));
  expect(button("Retry status")).toBeEnabled();
  read = originalRead;
  await act(async () => rerender(personalModels(false)));
  await act(async () => rerender(personalModels()));
  expect(screen.getByText("Not connected")).toBeVisible();
});

it("drops old allowance after refreshing a slot that remains connected", async () => {
  account = connected;
  refresh = (force) =>
    force
      ? new Response(
          JSON.stringify({
            ...connected,
            plan_type: "plus",
            allowance: { windows: [], limits_observed_at: null },
          }),
        )
      : new Response(JSON.stringify(connected));
  await act(async () => render(personalModels()));
  const reading: ModelAccountUsage = {
    connection: null,
    reported_tokens_7d: null,
    incomplete: false,
    limits_observed_at: new Date().toISOString(),
    windows: [
      {
        label: "5-hour window",
        remaining_percent: 75,
        resets_at: new Date(Date.now() + 60_000).toISOString(),
      },
    ],
  };
  usage = [reading];
  await click("Show usage");
  expect(screen.getByRole("progressbar")).toBeVisible();
  // A different login can look identical in the status snapshot.
  usage = [{ ...reading, limits_observed_at: null, windows: [] }];
  await click("Refresh status");
  expect(screen.getByText("Connected · plus")).toBeVisible();
  expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  expect(button("Show usage")).toBeEnabled();
  expect(requests()).toHaveLength(1);
  expect(refreshes().map(([, init]) => init?.body)).toEqual([
    '{"force":false}',
    '{"force":true}',
  ]);
  await click("Show usage");
  expect(screen.getByText("No attributed token reports")).toBeVisible();
  expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
});

it("checks allowance only when the connected personal card is visible and aborts on section exit", async () => {
  account = connected;
  refresh = () => new Promise(() => {});
  const { rerender } = await act(async () => render(personalModels(false)));
  expect(requests()).toHaveLength(1);
  expect(refreshes()).toHaveLength(0);
  await act(async () => rerender(personalModels()));
  expect(screen.getByRole("status")).toHaveTextContent("Checking allowance…");
  expect(refreshes()).toHaveLength(1);
  const [, init] = refreshes()[0];
  expect(init?.body).toBe('{"force":false}');
  await act(async () => rerender(personalModels(false)));
  expect(init?.signal?.aborted).toBe(true);
});

it("waits for the re-entry list before checking allowance again", async () => {
  account = connected;
  refresh = () => new Response(JSON.stringify(connected));
  const { rerender } = await act(async () => render(personalModels()));
  expect(requests()).toHaveLength(1);
  expect(refreshes()).toHaveLength(1);
  await act(async () => rerender(personalModels(false)));

  const reentry = deferredResponse();
  read = () => reentry.promise;
  await act(async () => rerender(personalModels()));
  expect(requests()).toHaveLength(2);
  expect(refreshes()).toHaveLength(1);
  expect(screen.getByRole("status")).toHaveTextContent(
    "Checking model accounts",
  );

  await act(async () => reentry.resolve(json({ accounts: [connected] })));
  expect(refreshes().map(([, init]) => init?.body)).toEqual([
    '{"force":false}',
    '{"force":false}',
  ]);
  expect(refreshes()[1][1]?.signal?.aborted).toBe(false);
});

it.each(["empty", "older"] as const)(
  "keeps live allowance when Show usage returns an %s quota snapshot",
  async (snapshot) => {
    const now = new Date("2030-01-15T12:00:00Z");
    vi.setSystemTime(now);
    const reading = {
      label: "5-hour window",
      remaining_percent: 68,
      resets_at: new Date(+now + 60_000).toISOString(),
    };
    const live = {
      ...connected,
      allowance: { windows: [reading], limits_observed_at: now.toISOString() },
    };
    const empty = { windows: [], limits_observed_at: null };
    const quota =
      snapshot === "empty"
        ? empty
        : {
            windows: [{ ...reading, remaining_percent: 42 }],
            limits_observed_at: new Date(+now - 60_000).toISOString(),
          };
    const report: ModelAccountUsage = {
      ...quota,
      connection: null,
      reported_tokens_7d: 4321,
      incomplete: false,
    };

    account = { ...connected, allowance: empty };
    const liveResponse = deferredResponse();
    const usageResponse = deferredResponse();
    refresh = () => liveResponse.promise;
    await show();
    expect(refreshes()).toHaveLength(1);
    vi.mocked(fetch).mockImplementationOnce((url, init) => {
      expect(url).toBe(`${path}/codex/usage`);
      expect(init?.method).toBe("GET");
      return usageResponse.promise;
    });

    if (snapshot === "empty") await click("Show usage");
    await act(async () =>
      liveResponse.resolve(new Response(JSON.stringify(live))),
    );
    const meter = () =>
      screen.getByRole("progressbar", { name: reading.label });
    expect(meter()).toHaveValue(68);
    if (snapshot === "older") await click("Show usage");
    expect(button("Loading usage…")).toBeDisabled();

    await act(async () =>
      usageResponse.resolve(new Response(JSON.stringify([report]))),
    );
    expect(meter()).toHaveValue(68);
    expect(screen.getByText(`${(4321).toLocaleString()} tokens`)).toBeVisible();
  },
);

it.each([404, 405, 204])(
  "manual refresh handles HTTP %i without guessing from its message",
  async (status) => {
    account = connected;
    refresh = () => new Response(null, { status: 404 });
    await show();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    refresh = () => new Response(null, { status });
    account = null;
    await click("Refresh status");
    expect(refreshes()).toHaveLength(2);
    expect(refreshes()[1][1]?.body).toBe('{"force":true}');
    expect(requests()).toHaveLength(status === 204 ? 1 : 2);
    expect(screen.getByText(/No personal model accounts/)).toBeVisible();
  },
);

it.each([
  [401, "Your session has expired"],
  [403, "Connections are not available"],
  [409, "Codex account configuration changed"],
  [503, "Could not complete the request"],
])(
  "manual refresh surfaces HTTP %i instead of falling back",
  async (status, message) => {
    await show();
    refresh = () =>
      new Response(
        JSON.stringify({ detail: "Codex account configuration changed" }),
        { status },
      );
    await click("Refresh status");
    expect(screen.getByRole("alert")).toHaveTextContent(message);
    expect(requests()).toHaveLength(1);
    expect(button("Retry status")).toBeEnabled();
  },
);

it("shows the models, starts sign-in, and polls until Codex is connected", async () => {
  await show();
  expect(
    screen.getByRole("heading", { name: "Codex (ChatGPT)" }),
  ).toBeVisible();
  expect(screen.getByText("Models: Sol, Astra")).toBeVisible();
  expect(screen.getByText("Not connected")).toBeVisible();

  await click("Connect Codex");
  expect(fetch).toHaveBeenCalledWith(
    `${path}/codex/connect`,
    expect.objectContaining({ method: "POST" }),
  );
  expect(screen.getByText(code)).toBeVisible();
  const link = screen.getByRole("link", { name: "Open OpenAI sign-in" });
  expect(link).toHaveAttribute("href", verificationUrl);
  expect(link).toHaveAttribute("target", "_blank");
  expect(link).toHaveAttribute("rel", "noopener noreferrer");
  expect(screen.getByText("Waiting for sign-in…")).toBeVisible();
  await click("Copy code");
  expect(writeText).toHaveBeenCalledWith(code);
  expect(screen.getByRole("status")).toHaveTextContent("Copied");

  await advance(2499);
  expect(requests()).toHaveLength(1);
  await advance(1);
  expect(requests()).toHaveLength(2);
  expect(refreshes()).toHaveLength(0);
  expect(screen.getByText(code)).toBeVisible();
  account = {
    ...connected,
    challenge: {
      ...pending(),
      user_code: "",
      verification_url: "",
      status: "completed",
    },
  };
  await advance(2500);
  expect(screen.getByText("Connected · pro")).toBeVisible();
  expect(screen.queryByText(code)).not.toBeInTheDocument();
  await advance(5000);
  expect(requests()).toHaveLength(3);
  expect(refreshes()).toHaveLength(1);
  expect(refreshes()[0][1]?.body).toBe('{"force":false}');
});

it("keeps the device code usable without exposing an unsafe browser URL", async () => {
  account = {
    ...disconnected,
    challenge: { ...pending(), verification_url: "http://device.invalid" },
  };
  await show();
  expect(screen.queryByRole("link")).not.toBeInTheDocument();
  expect(screen.getByText(/browser link unavailable/i)).toBeVisible();
  expect(button("Copy code")).toBeEnabled();
  expect(button("Cancel")).toBeEnabled();
});

it("offers manual copying when clipboard access fails", async () => {
  account = { ...disconnected, challenge: pending() };
  writeText.mockRejectedValueOnce(new Error("Clipboard unavailable"));
  await show();
  await click("Copy code");
  expect(screen.getByRole("status")).toHaveTextContent(
    "Copy the code manually",
  );
  expect(screen.getByText(code)).toBeVisible();
});

it("cancels sign-in and aborts an in-flight poll before reloading status", async () => {
  account = { ...disconnected, challenge: pending() };
  await show();
  const originalRead = read;
  let reply!: (response: Response) => void;
  read = () =>
    new Promise((resolve) => {
      reply = resolve;
    });
  await advance(2500);
  const signal = requests()[1][1]?.signal;
  read = originalRead;

  await click("Cancel");
  expect(signal?.aborted).toBe(true);
  expect(fetch).toHaveBeenCalledWith(
    `${path}/codex/cancel`,
    expect.objectContaining({ method: "POST" }),
  );
  await act(async () =>
    reply(json({ accounts: [{ ...disconnected, challenge: pending() }] })),
  );
  expect(screen.queryByText(code)).not.toBeInTheDocument();
  expect(button("Connect Codex")).toBeEnabled();
  await advance(5000);
  expect(requests()).toHaveLength(3);
});

it("polls through two pending Codex statuses before completing", async () => {
  await show();
  await click("Connect Codex");
  for (let i = 0; i < 2; i++) {
    await advance(2500);
    expect(screen.getByText("Waiting for sign-in…")).toBeVisible();
  }
  expect(requests().filter(([, init]) => init?.method === "GET")).toHaveLength(
    3,
  );
  account = { ...connected, challenge: { ...pending(), status: "completed" } };
  await advance(2500);
  expect(screen.getByText("Connected · pro")).toBeVisible();
  expect(screen.queryByText("Waiting for sign-in…")).not.toBeInTheDocument();
});

it.each(["cancelled", "completed", "absent"] as const)(
  "keeps the existing Codex account connected while polling a reconnect (%s)",
  async (outcome) => {
    account = connected;
    await show();
    await click("Reconnect");
    expect(screen.getByText("Connected · pro")).toBeVisible();
    await advance(2500);
    expect(screen.getByText("Waiting for sign-in…")).toBeVisible();
    await advance(2500);
    expect(requests()).toHaveLength(3);
    expect(refreshes()).toHaveLength(1);
    if (outcome === "cancelled") await click("Cancel");
    else {
      account = {
        ...connected,
        challenge:
          outcome === "completed" ? { ...pending(), status: outcome } : null,
      };
      await advance(2500);
    }
    expect(screen.getByText("Connected · pro")).toBeVisible();
    expect(button("Reconnect")).toBeEnabled();
    await advance(5000);
    expect(requests()).toHaveLength(4);
    expect(refreshes().map(([, init]) => init?.body)).toEqual(
      outcome === "cancelled"
        ? ['{"force":false}']
        : ['{"force":false}', '{"force":false}'],
    );
  },
);

it("disconnects a connected account only after confirmation", async () => {
  account = connected;
  await show();
  const dialog = () =>
    within(screen.getByRole("dialog", { name: /Disconnect Codex/ }));
  await click("Disconnect");
  await act(async () =>
    fireEvent.click(dialog().getByRole("button", { name: "Cancel" })),
  );
  expect(
    vi
      .mocked(fetch)
      .mock.calls.filter(([url]) => url === `${path}/codex/disconnect`),
  ).toHaveLength(0);
  await click("Disconnect");
  await act(async () =>
    fireEvent.click(dialog().getByRole("button", { name: "Disconnect" })),
  );
  expect(fetch).toHaveBeenCalledWith(
    `${path}/codex/disconnect`,
    expect.objectContaining({ method: "POST" }),
  );
  expect(screen.getByText("Not connected")).toBeVisible();
  expect(refreshes()).toHaveLength(1);
});

it("offers Disconnect when retained credentials need reconnecting", async () => {
  account = { ...disconnected, has_credentials: true };
  await show();
  expect(screen.getByText("Needs reconnect")).toBeVisible();
  expect(button("Disconnect")).toBeEnabled();
});

it("allows Disconnect but not a new sign-in after models are removed", async () => {
  account = { ...connected, models: [] };
  await show();
  expect(screen.getByText("No models currently configured")).toBeVisible();
  expect(
    screen.queryByRole("button", { name: /Connect Codex|Reconnect/ }),
  ).not.toBeInTheDocument();
  await click("Disconnect");
  const dialog = within(
    screen.getByRole("dialog", { name: /Disconnect Codex/ }),
  );
  await act(async () =>
    fireEvent.click(dialog.getByRole("button", { name: "Disconnect" })),
  );
  expect(fetch).toHaveBeenCalledWith(
    `${path}/codex/disconnect`,
    expect.objectContaining({ method: "POST" }),
  );
  expect(
    screen.queryByRole("region", { name: "Model accounts" }),
  ).not.toBeInTheDocument();
});

it("allows Cancel with no configured models", async () => {
  account = {
    ...disconnected,
    models: [],
    challenge: pending(),
  };
  await show();
  expect(screen.getByText("No models currently configured")).toBeVisible();
  expect(screen.getByText(code)).toBeVisible();
  await click("Cancel");
  expect(fetch).toHaveBeenCalledWith(
    `${path}/codex/cancel`,
    expect.objectContaining({ method: "POST" }),
  );
  expect(
    screen.queryByRole("region", { name: "Model accounts" }),
  ).not.toBeInTheDocument();
});

it.each([
  "Device code sign-in is not enabled on the OpenAI auth server.",
  "Too many Codex sign-ins are in progress. Try again shortly.",
])("shows the connect action's 503 detail: %s", async (detail) => {
  await show();
  vi.mocked(fetch).mockResolvedValueOnce(
    new Response(JSON.stringify({ detail }), { status: 503 }),
  );
  await click("Connect Codex");
  expect(screen.getByRole("alert")).toHaveTextContent(detail);
  expect(button("Connect Codex")).toBeEnabled();
});

it.each([
  ["failed", "OpenAI sign-in failed.", "OpenAI sign-in failed."],
  ["expired", null, "Codex sign-in expired."],
] as const)(
  "stops polling and allows another attempt when sign-in is %s",
  async (status, error, message) => {
    account = { ...disconnected, challenge: pending() };
    await show();
    account = {
      ...disconnected,
      challenge: {
        ...pending(),
        user_code: "",
        verification_url: "",
        status,
        error,
      },
    };
    await advance(2500);
    expect(screen.getByRole("alert")).toHaveTextContent(message);
    expect(screen.queryByText(code)).not.toBeInTheDocument();
    expect(button("Connect Codex")).toBeEnabled();
    await advance(5000);
    expect(requests()).toHaveLength(2);
  },
);

it("accepts a connected snapshot when a poll crosses expires_at", async () => {
  account = { ...disconnected, challenge: pending(3) };
  await show();
  let reply!: (response: Response) => void;
  read = () =>
    new Promise((resolve) => {
      reply = resolve;
    });
  await advance(2500);
  const signal = requests()[1][1]?.signal;
  await advance(500);
  expect(signal?.aborted).toBe(false);
  expect(screen.getByText(code)).toBeVisible();

  await act(async () => reply(json({ accounts: [connected] })));
  expect(screen.getByText("Connected · pro")).toBeVisible();
  expect(screen.queryByText(code)).not.toBeInTheDocument();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  await advance(5000);
  expect(requests()).toHaveLength(2);
});

it("aborts a stalled poll on unmount", async () => {
  account = { ...disconnected, challenge: pending() };
  await show();
  read = () => new Promise(() => {});
  await advance(2500);
  const signal = requests()[1][1]?.signal;
  expect(signal?.aborted).toBe(false);
  cleanup();
  expect(signal?.aborted).toBe(true);
  await advance(5000);
  expect(requests()).toHaveLength(2);
});

it("stops on a polling error and lets the user retry the status request", async () => {
  account = { ...disconnected, challenge: pending() };
  await show();
  const originalRead = read;
  read = () => new Response(null, { status: 503 });
  await advance(2500);
  expect(screen.getByRole("alert")).toHaveTextContent(
    "Could not complete the request",
  );
  await advance(5000);
  expect(requests()).toHaveLength(2);
  account = connected;
  read = originalRead;
  await click("Retry status");
  expect(refreshes()[0][1]?.body).toBe('{"force":true}');
  expect(screen.getByText("Connected · pro")).toBeVisible();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

const dashboardPath = "/api/model-accounts";
const dashboardHost: SharedModelAccount = {
  ...disconnected,
  models: [],
  active_source: "host",
  host_fallback_connected: true,
  host_fallback_plan_type: "plus",
};

it("does not check live allowance on a connected shared card", async () => {
  vi.mocked(fetch).mockResolvedValueOnce(
    json({ accounts: [{ ...dashboardHost, ...connected }] }),
  );
  await show(true);
  expect(screen.getByText("Connected (Dashboard-managed) · pro")).toBeVisible();
  expect(fetch).toHaveBeenCalledTimes(1);
});

it("lets an administrator override host fallback before any models are configured, with cancellable dashboard polls", async () => {
  setSignedInUser("@visitor:example.org");
  vi.mocked(fetch)
    .mockResolvedValueOnce(json({ accounts: [dashboardHost] }))
    .mockResolvedValueOnce(json(pending()))
    .mockImplementationOnce(() => new Promise(() => {}));
  await show(true);
  expect(
    screen.getByRole("heading", { name: "Shared Model Connections" }),
  ).toBeVisible();
  expect(screen.getByText(/consume the active ChatGPT account/)).toBeVisible();
  expect(screen.getByText("Using host CLI login · plus")).toBeVisible();
  expect(
    screen.queryByRole("button", { name: "Disconnect" }),
  ).not.toBeInTheDocument();
  await click("Connect Codex");
  expect(screen.getByText(code)).toBeVisible();
  await advance(2500);
  expect(fetch).toHaveBeenNthCalledWith(
    2,
    `${dashboardPath}/codex/connect`,
    expect.objectContaining({
      credentials: "same-origin",
      method: "POST",
      headers: { "Content-Type": "application/json" },
    }),
  );
  const [path, options] = vi.mocked(fetch).mock.calls[2];
  expect(path).toBe(dashboardPath);
  expect(options?.signal?.aborted).toBe(false);
  cleanup();
  expect(options?.signal?.aborted).toBe(true);
});

it.each([true, false])(
  "explains dashboard-managed credentials and safely disconnects (usable: %s)",
  async (usable) => {
    const saved: SharedModelAccount = {
      ...dashboardHost,
      models: ["sol"],
      active_source: "dashboard",
      has_credentials: true,
      connected: usable,
      plan_type: usable ? "pro" : null,
    };
    vi.mocked(fetch)
      .mockResolvedValueOnce(json({ accounts: [saved] }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      // The badge should update optimistically, even before the status read returns.
      .mockImplementationOnce(() => new Promise(() => {}));
    await show(true);
    expect(screen.getByText("Models: sol")).toBeVisible();
    expect(
      screen.getByText(
        usable
          ? "Connected (Dashboard-managed) · pro"
          : "Stored dashboard login needs attention",
      ),
    ).toBeVisible();
    if (!usable) expect(screen.getByText(/blocks host fallback/)).toBeVisible();
    expect(button("Reconnect")).toBeEnabled();
    await click("Disconnect");
    const dialog = screen.getByRole("dialog", { name: /Disconnect Codex/ });
    expect(dialog).toHaveTextContent(
      "Host CLI files (CODEX_HOME or ~/.codex) are never modified.",
    );
    expect(dialog).toHaveTextContent(
      "If a host CLI login exists, it will become active again.",
    );
    await act(async () =>
      fireEvent.click(
        within(dialog).getByRole("button", { name: "Disconnect" }),
      ),
    );
    expect(fetch).toHaveBeenCalledWith(
      `${dashboardPath}/codex/disconnect`,
      expect.objectContaining({ method: "POST" }),
    );
    expect(screen.getByText("Using host CLI login · plus")).toBeVisible();
  },
);

it("uses an administrator-specific 403 message and keeps status retry available", async () => {
  vi.mocked(fetch).mockResolvedValueOnce(new Response(null, { status: 403 }));
  await show(true);
  expect(screen.getByRole("alert")).toHaveTextContent(
    "Administrator access required.",
  );
  expect(button("Retry status")).toBeEnabled();
});

it("keeps named rows, sign-ins and usage independent", async () => {
  const reportedAt = "2026-12-14T16:29:47Z";
  const resetsAt = "2026-12-14T19:41:52Z";
  vi.setSystemTime(new Date(reportedAt));
  const time = new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
  const rows: Record<string, ModelAccount> = Object.fromEntries(
    ["work", "personal"].map((connection) => [
      connection,
      {
        ...disconnected,
        connection,
        display_name: `Codex (ChatGPT) · ${connection}`,
        models: [`Sol (${connection})`],
      },
    ]),
  );
  const reading = {
    label: "5-hour window",
    remaining_percent: 74.5,
    resets_at: resetsAt,
  };
  const missing = { windows: [], limits_observed_at: null, stale: false };
  rows.personal = {
    ...rows.personal,
    connected: true,
    has_credentials: true,
    allowance: {
      windows: [reading],
      limits_observed_at: reportedAt,
      stale: true,
    },
  };
  let personalWindows: ModelAccountUsage["windows"] = [];
  const delayedRead: { pause: boolean; release?: () => void } = {
    pause: false,
  };
  vi.mocked(fetch).mockImplementation(async (url) => {
    if (String(url).endsWith("/refresh"))
      return new Response(null, { status: 404 });
    if (url === path) {
      const snapshot = json({ accounts: Object.values(rows) });
      if (!delayedRead.pause) return snapshot;
      delayedRead.pause = false;
      return new Promise((resolve) => {
        delayedRead.release = () => resolve(snapshot);
      });
    }
    if (url === `${path}/codex/usage`)
      return new Response(
        JSON.stringify([
          {
            connection: "work",
            reported_tokens_7d: 1234,
            incomplete: true,
            windows: [],
            limits_observed_at: null,
          },
          {
            connection: "personal",
            reported_tokens_7d: null,
            incomplete: true,
            windows: personalWindows,
            limits_observed_at: personalWindows.length ? reportedAt : null,
          },
        ]),
      );
    const match = String(url).match(
      /\/codex\/(work|personal)\/(connect|cancel)$/,
    );
    if (!match) throw new Error(`Unexpected request: ${url}`);
    const [, slot, action] = match;
    const challenge =
      action === "connect" ? { ...pending(), user_code: `${slot}-code` } : null;
    rows[slot] = { ...rows[slot], challenge };
    return challenge ? json(challenge) : new Response(null, { status: 204 });
  });
  await show();
  const usageReads = () =>
    vi
      .mocked(fetch)
      .mock.calls.filter(([url]) => url === `${path}/codex/usage`);
  const row = (slot: string) =>
    within(screen.getByRole("group", { name: `Codex (ChatGPT) · ${slot}` }));
  expect(usageReads()).toHaveLength(0);
  expect(row("work").queryByRole("progressbar")).not.toBeInTheDocument();
  expect(
    row("personal").getByRole("progressbar", { name: "5-hour window" }),
  ).toHaveValue(74.5);
  expect(row("personal").getByText(/Stale/)).toBeVisible();
  expect(row("personal").getByText(/Resets/)).toBeVisible();
  expect(
    row("personal").getByText(time.format(new Date(resetsAt))),
  ).toHaveAttribute("datetime", resetsAt);
  await click("Show usage");
  expect(usageReads()).toHaveLength(1);
  expect(
    row("personal").getByText("No active allowance reading."),
  ).toBeVisible();
  expect(row("work").getByText("Models: Sol (work)")).toBeVisible();
  expect(
    row("work").getByText("From configured agents and other visible sessions."),
  ).toBeVisible();
  expect(
    row("work").getByText(`${(1234).toLocaleString()} tokens`, {
      exact: false,
    }),
  ).toBeVisible();
  expect(
    row("work").getByText("Some usage reports could not be read."),
  ).toBeVisible();
  expect(
    row("personal").getByText("Some usage reports could not be read."),
  ).toBeVisible();
  expect(
    row("personal").queryByText("No attributed token reports"),
  ).not.toBeInTheDocument();
  await act(async () =>
    fireEvent.click(row("work").getByRole("button", { name: "Connect Codex" })),
  );
  delayedRead.pause = true;
  await advance(2500);
  expect(delayedRead.release).toBeTypeOf("function");
  await act(async () =>
    fireEvent.click(row("personal").getByRole("button", { name: "Reconnect" })),
  );
  // The work poll's snapshot predates the personal sign-in. It must not overwrite the personal row.
  await act(async () => delayedRead.release?.());
  expect(row("work").getByText("work-code")).toBeVisible();
  expect(row("personal").getByText("personal-code")).toBeVisible();
  await act(async () =>
    fireEvent.click(row("work").getByRole("button", { name: "Cancel" })),
  );
  expect(row("work").queryByText("work-code")).not.toBeInTheDocument();
  expect(row("personal").getByText("personal-code")).toBeVisible();
  expect(row("work").queryByText(/Some usage reports/)).not.toBeInTheDocument();
  expect(row("personal").queryByRole("progressbar")).not.toBeInTheDocument();
  expect(usageReads()).toHaveLength(1);
  personalWindows = [reading];
  await act(async () =>
    fireEvent.click(screen.getByRole("button", { name: "Show usage" })),
  );
  const personalMeter = row("personal").getByRole("progressbar", {
    name: "5-hour window",
  });
  expect(personalMeter).toHaveValue(74.5);
  expect(personalMeter).toBeVisible();
  rows.personal.allowance = {
    windows: [{ ...reading, remaining_percent: 61.5 }],
    limits_observed_at: new Date().toISOString(),
    stale: false,
  };
  await advance(2500);
  expect(row("personal").getByText("personal-code")).toBeVisible();
  expect(
    row("personal").getByRole("progressbar", { name: "5-hour window" }),
  ).toHaveValue(61.5);
  expect(
    row("personal").getByText("Some usage reports could not be read."),
  ).toBeVisible();
  rows.personal = {
    ...rows.personal,
    connected: true,
    has_credentials: true,
    challenge: { ...pending(), status: "completed" },
    allowance: missing,
  };
  await advance(2500);
  expect(row("personal").getByText("Connected")).toBeVisible();
  const personalChecks = vi
    .mocked(fetch)
    .mock.calls.filter(([url]) => url === `${path}/codex/personal/refresh`);
  expect(personalChecks.map(([, init]) => init?.body)).toEqual([
    '{"force":false}',
    '{"force":false}',
  ]);
  expect(
    row("personal").queryByRole("progressbar", { name: "5-hour window" }),
  ).not.toBeInTheDocument();
  expect(usageReads()).toHaveLength(2);
  // Refresh usage reads the new report without needing a status request.
  await click("Show usage");
  const percent = new Intl.NumberFormat(undefined, {
    style: "percent",
    maximumFractionDigits: 1,
  });
  expect(
    row("personal").getByText(`${percent.format(0.745)} left`).tagName,
  ).toBe("STRONG");
  for (const stamp of [reportedAt, resetsAt]) {
    expect(
      row("personal").getByText(time.format(new Date(stamp))),
    ).toHaveAttribute("datetime", stamp);
  }
  expect(row("work").queryByRole("progressbar")).not.toBeInTheDocument();
  expect(row("work").getByText("Not connected")).toBeVisible();
  personalWindows = [];
  await click("Refresh usage");
  expect(row("personal").queryByRole("progressbar")).not.toBeInTheDocument();
  rows.personal.allowance = {
    windows: [reading],
    limits_observed_at: reportedAt,
    stale: false,
  };
  await act(async () =>
    fireEvent.click(
      row("personal").getByRole("button", { name: "Refresh status" }),
    ),
  );
  expect(row("personal").getByRole("progressbar")).toHaveValue(74.5);
  expect(row("personal").getByText(/Resets/)).toBeVisible();
  expect(row("personal").queryByText(/tokens/)).not.toBeInTheDocument();
});

it.each([true, false])(
  "expires each allowance without fetching again (passive: %s)",
  async (passive) => {
    const observedAt = new Date("2026-12-14T16:00:00Z");
    vi.setSystemTime(observedAt);
    const limits = {
      limits_observed_at: observedAt.toISOString(),
      windows: [
        {
          label: "5-hour window",
          remaining_percent: 0,
          resets_at: new Date(+observedAt + 1_000).toISOString(),
        },
        {
          label: "7-day window",
          remaining_percent: 74,
          resets_at: new Date(+observedAt + 3_000).toISOString(),
        },
      ],
    };
    account = passive ? { ...connected, allowance: limits } : connected;
    usage = [
      {
        ...limits,
        connection: null,
        reported_tokens_7d: 1234,
        incomplete: false,
      },
    ];
    await show();
    expect(fetch).toHaveBeenCalledTimes(2);
    if (!passive) {
      expect(screen.queryByText(/No active allowance/)).not.toBeInTheDocument();
      await click("Show usage");
    }
    const short = screen.getByRole("progressbar", { name: "5-hour window" });
    expect(screen.getAllByText(/Resets/)).toHaveLength(2);
    expect(short).toHaveProperty("max", 100);
    expect(short).toHaveProperty("value", 0);
    const zero = new Intl.NumberFormat(undefined, { style: "percent" }).format(
      0,
    );
    expect(short).toHaveAttribute("aria-valuetext", `${zero} left`);
    expect(screen.getByText(`${zero} left`)).toBeVisible();
    expect(
      screen.getByRole("progressbar", { name: "7-day window" }),
    ).toHaveProperty("value", 74);
    await advance(999);
    expect(short).toBeVisible();
    await advance(1);
    expect(short).not.toBeInTheDocument();
    expect(screen.getAllByText(/Resets/)).toHaveLength(1);
    expect(
      screen.getByRole("progressbar", { name: "7-day window" }),
    ).toBeVisible();
    await advance(2_000);
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
    if (passive)
      expect(screen.getByText("No active allowance reading.")).toBeVisible();
    else
      expect(
        screen.getByText(`${(1234).toLocaleString()} tokens`),
      ).toBeVisible();
    expect(fetch).toHaveBeenCalledTimes(passive ? 2 : 3);
  },
);

it("allows retry and aborts a manual usage read on disconnect", async () => {
  const accountFetch = vi.mocked(fetch).getMockImplementation()!;
  account = {
    ...connected,
    allowance: {
      limits_observed_at: new Date().toISOString(),
      windows: [
        {
          label: "5-hour window",
          remaining_percent: 74,
          resets_at: new Date(Date.now() + 60_000).toISOString(),
        },
      ],
    },
  };
  let attempts = 0;
  let signal: AbortSignal | null | undefined;
  let finish: ((response: Response) => void) | undefined;
  vi.mocked(fetch).mockImplementation(async (url, options) => {
    if (url !== `${path}/codex/usage`) return accountFetch(url, options);
    if (++attempts === 1) return new Response(null, { status: 503 });
    signal = options?.signal;
    return new Promise((resolve) => {
      finish = resolve;
    });
  });
  await show();
  expect(attempts).toBe(0);
  expect(screen.getByRole("progressbar")).toBeVisible();
  await click("Show usage");
  expect(screen.getByRole("alert")).toHaveTextContent("Could not load usage.");
  await click("Show usage");
  expect(screen.getByRole("button", { name: "Loading usage…" })).toBeDisabled();
  read = () => new Promise(() => {});
  await click("Disconnect");
  const confirmation = within(
    screen.getByRole("dialog", { name: /Disconnect Codex/ }),
  );
  await act(async () =>
    fireEvent.click(confirmation.getByRole("button", { name: "Disconnect" })),
  );
  expect(signal?.aborted).toBe(true);
  expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  await act(async () => finish?.(new Response("[]")));
  expect(screen.getByRole("button", { name: "Show usage" })).toBeEnabled();
  expect(attempts).toBe(2);
});
