import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  credentialService,
  expectNoAction,
  oauthStatus,
  pressInDialog,
} from "@/test/egressServiceTestKit";
import { mockOAuthBroadcast } from "@/test/oauthBroadcast";
import { StandaloneConnectionsHost } from "./StandaloneConnectionsHost";
import { setSignedInUser } from "./request";
import type {
  AgentConnections,
  ConnectionService,
  EgressCredentialService,
} from "./types";

const service: ConnectionService = {
  icon: null,
  provider: "mail",
  is_shared: false,
  can_manage: true,
  display_name: "Mail",
  description: "Read your email.",
  tools: ["mail"],
  consent_group: null,
};
const status = {
  provider: "mail",
  connected: false,
  can_connect: true,
  reset_required: false,
  account_label: null,
  service_account: false,
};
const json = (value: unknown, code = 200) =>
  new Response(JSON.stringify(value), { status: code });

const catalog = (services: (typeof service)[]) => ({
  agents: [
    {
      agent_name: "personal",
      agent_display_name: "Personal assistant",
      is_shared: false,
      managers: [],
      can_use: true,
      mcp_available: true,
      services,
      tools: services.flatMap((item) =>
        item.tools.map((name) => ({
          name,
          display_name: item.display_name,
          description: item.description,
          provider: item.provider,
          mcp_available: true,
          icon: item.icon,
        })),
      ),
    },
  ],
});

it("falls back cleanly when an agent's Matrix picture cannot load", async () => {
  installApi({
    "/api/connections": async () => json(catalog([])),
    "/api/connections/mcp/selection": async () => json({ enabled: false }),
  });
  render(<StandaloneConnectionsHost />);
  const rowButton = await screen.findByRole("button", {
    name: "Expand Personal assistant",
  });
  const image = rowButton.querySelector("img")!;
  expect(image).toHaveAttribute(
    "src",
    "/api/connections/agents/personal/avatar",
  );
  fireEvent.error(image);
  expect(rowButton.querySelector("img")).toBeNull();
  fireEvent.click(rowButton);
  expect(rowButton).toHaveAttribute("aria-expanded", "true");
});

it("shows shared connection availability without account controls for agent users", async () => {
  installApi({
    "/api/connections": async () =>
      json(catalog([{ ...service, is_shared: true, can_manage: false }])),
    "/api/connections/mcp/selection": async () =>
      json({ enabled: true, agents: {} }),
    "/api/connections/agents/personal/mail/status": async () =>
      json({ ...status, connected: true, can_connect: false }),
  });
  render(<StandaloneConnectionsHost />);
  await expandAgent();
  expect(await screen.findByText("Connected")).toBeVisible();
  expect(
    screen.getByText("Shared with everyone using Personal assistant."),
  ).toBeVisible();
  expect(
    screen.queryByRole("button", { name: /^Disconnect Mail for / }),
  ).not.toBeInTheDocument();
  expect(
    screen.queryByRole("button", { name: /^Connect Mail for / }),
  ).not.toBeInTheDocument();
  expect(
    screen.getByRole("checkbox", {
      name: "Expose Mail for Personal assistant through MCP",
    }),
  ).toBeEnabled();
});

const mailPath = "/api/connections/agents/personal/mail";
const issueDetail = "MindRoom could not verify access to the destination.";
const clientSetupGuidance =
  "This service needs its OAuth client saved in the MindRoom dashboard before it can connect.";
const registrationRefusedGuidance =
  "The authorization server refused automatic OAuth client registration. " +
  "An administrator can configure a custom OAuth client in the MindRoom dashboard.";

it.each([
  [
    "temporarily_unavailable",
    "Check unavailable",
    ["Retry check", "Disconnect for Mail"],
  ],
  ["reauth_required", "Reconnect required", ["Reconnect Mail"]],
  [
    "destination_mismatch",
    "Destination unavailable",
    ["Reconnect Mail", "Disconnect for Mail"],
  ],
])(
  "shows the %s status and its actions to a manager",
  async (issue, label, actions) => {
    installApi({
      [`${mailPath}/status`]: async () =>
        json({ ...status, issue, issue_detail: issueDetail }),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    const statusLabel = await screen.findByText(label);
    expect(statusLabel).toHaveClass("bg-amber-500/12");
    expect(screen.getByText(issueDetail)).toBeVisible();
    for (const name of [
      "Retry check",
      "Reconnect Mail",
      "Disconnect for Mail",
    ]) {
      const button = screen.queryByRole("button", {
        name: new RegExp(
          `^${name.replace("Disconnect for Mail", "Disconnect Mail")} for `,
        ),
      });
      if (actions.includes(name)) expect(button).toBeEnabled();
      else expect(button).not.toBeInTheDocument();
    }
    expect(
      screen.queryByRole("button", { name: /Reset connection/ }),
    ).not.toBeInTheDocument();
  },
);

it("rechecks a temporary connection failure without reconnecting", async () => {
  let checks = 0;
  installApi({
    [`${mailPath}/status`]: async () =>
      json(
        ++checks === 1
          ? {
              ...status,
              issue: "temporarily_unavailable",
              issue_detail: issueDetail,
            }
          : { ...status, connected: true },
      ),
  });
  render(<StandaloneConnectionsHost />);
  await expandAgent();
  fireEvent.click(
    await screen.findByRole("button", { name: /^Retry check for / }),
  );
  await waitFor(() => expect(screen.getByText("Connected")).toBeVisible());
  expect(screen.queryByText(issueDetail)).not.toBeInTheDocument();
  expect(requests(`${mailPath}/status`)).toBe(2);
  expect(requests(`${mailPath}/connect`)).toBe(0);
});

it.each(["destination_mismatch", "reauth_required"])(
  "uses the normal confirmation to disconnect a saved grant with %s",
  async (issue) => {
    installApi({
      [`${mailPath}/status`]: async () =>
        json({ ...status, issue, has_saved_grant: true }),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    fireEvent.click(
      await screen.findByRole("button", { name: /^Disconnect Mail for / }),
    );
    expect(requests(`${mailPath}/disconnect`)).toBe(0);
    await pressInDialog("Disconnect");
    await waitFor(() => expect(requests(`${mailPath}/disconnect`)).toBe(1));
  },
);

it.each(["unscoped", "user"] as const)(
  "checks the advertised audience before connecting or resetting a standalone %s account",
  async (scope) => {
    const scopedService = {
      ...service,
      account_scope: scope,
      is_shared: scope === "unscoped",
    };
    let reset = true;
    installApi({
      "/api/connections": async () => json(catalog([scopedService])),
      [`${mailPath}/status`]: async () =>
        json({ ...status, account_scope: scope, reset_required: reset }),
      [`${mailPath}/disconnect`]: async () => {
        reset = false;
        return json({ status: "disconnected", provider: "mail" });
      },
      [`${mailPath}/connect`]: async () =>
        json({ detail: "Review who can use this account." }, 412),
    });
    vi.spyOn(window, "open").mockReturnValue({
      closed: false,
      close: vi.fn(),
      location: { href: "about:blank" },
      document: document.implementation.createHTMLDocument(),
    } as unknown as Window);
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    fireEvent.click(
      await screen.findByRole("button", {
        name: /^Reset connection Mail for /,
      }),
    );
    const audience =
      scope === "user"
        ? "This is your personal connection across agents that use it."
        : "Anyone using an agent without a scope";
    expect(screen.getByRole("dialog")).toHaveTextContent(audience);
    expect(screen.getByRole("dialog")).not.toHaveTextContent(
      "without tool approvals",
    );
    await pressInDialog("Reset connection");
    fireEvent.click(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    );
    const review = screen.getByRole("dialog");
    expect(review).toHaveTextContent(audience);
    if (scope === "user") {
      expect(review).toHaveTextContent(
        "Agent Keys services you already allowed can use the account for commands without tool approvals.",
      );
      expect(review).toHaveTextContent(
        "If a shared worker can use this account, others on that worker can act as you until access expires.",
      );
    }
    expect(requests(`${mailPath}/connect`)).toBe(0);
    await pressInDialog("Continue");
    expect(
      await screen.findByText("Review who can use this account."),
    ).toBeVisible();
    for (const action of ["disconnect", "connect"]) {
      expect(fetch).toHaveBeenCalledWith(
        `${mailPath}/${action}`,
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify({ expected_account_scope: scope }),
        }),
      );
    }
  },
);

it("requires the shared-account confirmation before reconnecting", async () => {
  const popup = {
    closed: false,
    close: vi.fn(),
    location: { href: "about:blank" },
    document: document.implementation.createHTMLDocument(),
  };
  const open = vi
    .spyOn(window, "open")
    .mockReturnValue(popup as unknown as Window);
  installApi({
    "/api/connections": async () =>
      json(catalog([{ ...service, is_shared: true }])),
    [`${mailPath}/status`]: async () =>
      json({ ...status, issue: "reauth_required" }),
    [`${mailPath}/connect`]: async () =>
      json({
        provider: service.provider,
        auth_url: "https://auth.example.com/authorize",
        completion_origin: window.location.origin,
      }),
  });
  render(<StandaloneConnectionsHost />);
  await expandAgent();
  fireEvent.click(
    await screen.findByRole("button", { name: /^Reconnect Mail for / }),
  );
  expect(
    screen.getByRole("dialog", { name: "Connect a shared account?" }),
  ).toBeVisible();
  expect(open).not.toHaveBeenCalled();
  await pressInDialog("Continue");
  await waitFor(() =>
    expect(popup.location.href).toBe("https://auth.example.com/authorize"),
  );
  expect(requests(`${mailPath}/connect`)).toBe(1);
  expect(open).toHaveBeenCalledOnce();
});

it("waits for a reconnect popup to answer even if the saved grant recovers on focus return", async () => {
  const broadcast = mockOAuthBroadcast();
  const popup = {
    closed: false,
    close: vi.fn(),
    location: { href: "about:blank" },
    document: document.implementation.createHTMLDocument(),
  };
  vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
  let connected = false;
  installApi({
    [`${mailPath}/status`]: async () =>
      json({
        ...status,
        connected,
        issue: connected ? null : "reauth_required",
        has_saved_grant: true,
      }),
    [`${mailPath}/connect`]: async () =>
      json({
        provider: "mail",
        auth_url: "https://auth.example.com/start",
        completion_origin: window.location.origin,
        flow_id: "mail-reconnect",
      }),
  });
  render(<StandaloneConnectionsHost />);
  await expandAgent();
  const reconnect = await screen.findByRole("button", {
    name: /^Reconnect Mail for /,
  });
  fireEvent.click(reconnect);
  await waitFor(() =>
    expect(popup.location.href).toBe("https://auth.example.com/start"),
  );

  const statusReads = requests(`${mailPath}/status`);
  connected = true;
  await act(async () => window.dispatchEvent(new Event("focus")));
  expect(requests(`${mailPath}/status`)).toBe(statusReads);
  expect(popup.close).not.toHaveBeenCalled();
  expect(reconnect).toBeDisabled();

  act(() => broadcast.send("mail", "connected", "mail-reconnect"));
  expect(await screen.findByText("Connected")).toBeVisible();
  expect(requests(`${mailPath}/status`)).toBe(statusReads + 1);
});

it("does not show a shared connection's issue or disconnected account to a viewer", async () => {
  installApi({
    "/api/connections": async () =>
      json(catalog([{ ...service, is_shared: true, can_manage: false }])),
    [`${mailPath}/status`]: async () =>
      json({
        ...status,
        can_connect: false,
        issue: "destination_mismatch",
        issue_detail: issueDetail,
        account_label: "account@example.com",
      }),
  });
  render(<StandaloneConnectionsHost />);
  await expandAgent();
  expect(
    await screen.findByText("Shared connection unavailable"),
  ).toBeVisible();
  expect(
    screen.getByText("Ask a credential manager to check this connection."),
  ).toBeVisible();
  expect(screen.queryByText(issueDetail)).not.toBeInTheDocument();
  expect(screen.queryByText("account@example.com")).not.toBeInTheDocument();
  expect(
    screen.queryByRole("button", {
      name: /^(Reconnect|Disconnect|Retry check)/,
    }),
  ).not.toBeInTheDocument();
});

it("keeps account management available without offering MCP access to management-only agents", async () => {
  const data = catalog([service]);
  data.agents[0].can_use = false;
  installApi({
    "/api/connections": async () => json(data),
    "/api/connections/mcp/selection": async () =>
      json({ enabled: true, agents: {} }),
  });
  render(<StandaloneConnectionsHost />);
  await expandAgent();
  expect(
    await screen.findByRole("button", { name: /^Connect Mail for / }),
  ).toBeEnabled();
  expect(
    screen.queryAllByRole("checkbox", { name: /Expose .* through MCP/ }),
  ).toHaveLength(0);
  expect(screen.getByText("Credential management only")).toBeInTheDocument();
});

describe("brokered API keys on agent cards", () => {
  const egressService = credentialService();

  it("says how many of the agent's API keys and accounts are set and links to where they are set", async () => {
    installEgress([
      { ...egressService, configured: true, key_configured: true },
      { ...egressService, name: "openai", display_name: "OpenAI" },
      // A limit is neither a key nor an account.
      { ...egressService, name: "github-limited", restrict_only: true },
    ]);
    render(<StandaloneConnectionsHost />);
    await expandAgent();

    expect(
      await screen.findByRole("heading", { name: "API keys and accounts" }),
    ).toBeInTheDocument();
    expect(screen.getByText("1 of 2 set")).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Manage services" }),
    ).toHaveAttribute(
      "href",
      `/connections/egress#egress-agent-${catalog([service]).agents[0].agent_name}`,
    );
    // The keys are set on the Agent Keys page only.
    expect(screen.queryByRole("row", { name: "GitHub" })).toBeNull();
    await expectNoAction(/key for |Connect GitHub/);
  });

  it("shows no API key section for agents without egress services", async () => {
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    await screen.findByRole("button", { name: /^Connect Mail for / });
    expect(
      screen.queryByRole("heading", { name: "API keys and accounts" }),
    ).toBeNull();
    expect(screen.queryByRole("link", { name: "Manage services" })).toBeNull();
  });

  it("shows no API key section when the agent's state sends null", async () => {
    installEgress(null);
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    await screen.findByRole("button", { name: /^Connect Mail for / });
    expect(
      screen.queryByRole("heading", { name: "API keys and accounts" }),
    ).toBeNull();
    expect(screen.queryByRole("link", { name: "Manage services" })).toBeNull();
  });

  it("links an eligible agent without services to the page where one can be added", async () => {
    installEgress([]);
    render(<StandaloneConnectionsHost />);
    await expandAgent();

    expect(
      await screen.findByRole("heading", { name: "API keys and accounts" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Manage services" }),
    ).toHaveAttribute(
      "href",
      `/connections/egress#egress-agent-${catalog([service]).agents[0].agent_name}`,
    );
    expect(screen.getByText("None")).toBeInTheDocument();
  });

  it("says View services instead of Manage services to someone who can change none of them", async () => {
    installEgress([{ ...egressService, is_shared: true, can_manage: false }]);
    render(<StandaloneConnectionsHost />);
    await expandAgent();

    const link = await screen.findByRole("link", { name: "View services" });
    expect(link).toHaveAttribute(
      "href",
      `/connections/egress#egress-agent-${catalog([service]).agents[0].agent_name}`,
    );
    expect(screen.queryByRole("link", { name: "Manage services" })).toBeNull();
  });

  it("keeps Manage services when the viewer can change at least one service", async () => {
    installEgress([
      { ...egressService, can_manage: false },
      { ...egressService, name: "openai", display_name: "OpenAI" },
    ]);
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    expect(
      await screen.findByRole("link", { name: "Manage services" }),
    ).toBeVisible();
    expect(screen.queryByRole("link", { name: "View services" })).toBeNull();
  });

  describe("one account in both sections", () => {
    // The Mail tool and the Gmail key service use the same account.
    let connected: boolean;
    beforeEach(() => {
      connected = true;
      const disconnect = async () => {
        connected = false;
        return json({ status: "disconnected", provider: "mail" });
      };
      installApi({
        "/api/connections": async () =>
          json(
            withEgress([
              {
                ...egressService,
                name: "gmail",
                display_name: "Gmail",
                configured: connected,
                active_source: connected ? "oauth" : null,
                oauth: oauthStatus({
                  provider: "mail",
                  display_name: "Mail",
                  connected,
                  account_label: connected ? "user@example.com" : null,
                }),
              },
            ]),
          ),
        "/api/connections/agents/personal/mail/status": async () =>
          json({
            ...status,
            connected,
            account_label: connected ? "user@example.com" : null,
          }),
        "/api/connections/agents/personal/mail/disconnect": disconnect,
      });
    });

    it("updates the API key count after a disconnect in the tool section", async () => {
      render(<StandaloneConnectionsHost />);
      await expandAgent();
      expect(await screen.findByText("1 of 1 set")).toBeInTheDocument();
      fireEvent.click(
        await screen.findByRole("button", { name: /^Disconnect Mail for / }),
      );
      await pressInDialog("Disconnect");

      expect(await screen.findByText("0 of 1 set")).toBeInTheDocument();
      // The change reloads the agent's state; the catalog itself is read once.
      expect(requests("/api/connections/agents/personal/state")).toBe(2);
      expect(requests("/api/connections")).toBe(1);
    });
  });
});

it("keeps agents that are not available through MCP out of the MCP selection", async () => {
  const data = catalog([{ ...service, is_shared: true, can_manage: false }]);
  data.agents[0].mcp_available = false;
  installApi({
    "/api/connections": async () => json(data),
    "/api/connections/mcp/selection": async () =>
      json({ enabled: true, agents: {} }),
    "/api/connections/agents/personal/mail/status": async () =>
      json({ ...status, connected: true, can_connect: false }),
  });
  render(<StandaloneConnectionsHost />);
  await expandAgent();
  expect(
    await screen.findByText(/shared with everyone using Personal assistant/i),
  ).toBeInTheDocument();
  expect(
    screen.queryAllByRole("checkbox", { name: /Expose .* through MCP/ }),
  ).toHaveLength(0);
  expect(
    within(
      screen
        .getByRole("button", { name: "Collapse Personal assistant" })
        .closest("tr")!,
    ).getByText("MindRoom only"),
  ).toBeVisible();
  expect(
    within(
      screen.getByRole("region", { name: "Personal assistant" }),
    ).getByText("MindRoom only"),
  ).toBeVisible();
});

it("does not explain MCP availability while the gateway is disabled", async () => {
  const data = catalog([service]);
  data.agents[0].mcp_available = false;
  installApi({
    "/api/connections": async () => json(data),
    "/api/connections/mcp/selection": async () => json({ enabled: false }),
  });
  render(<StandaloneConnectionsHost />);
  await screen.findByRole("button", { name: "Expand Personal assistant" });
  expect(
    screen.queryByTitle(
      "Runs tools with shared credentials, so it is not exposed through MCP",
    ),
  ).not.toBeInTheDocument();
});

/** The catalog of the personal agent, with these API key services. */
const withEgress = (egress_services: unknown[] | null) => ({
  agents: [{ ...catalog([service]).agents[0], egress_services }],
});
const installEgress = (egress_services: unknown[] | null) =>
  installApi({
    "/api/connections": async () => json(withEgress(egress_services)),
  });

type FixtureAgent = AgentConnections & {
  services: (ConnectionService & { connected?: boolean })[];
};

/**
 * A catalog fixture also spells out each agent's state, as the page shows it
 * once merged: whether each service is `connected` and the agent's
 * `egress_services`. The catalog route serves the fixture without them, and
 * an agent's state route serves them, read from the fixture anew each time.
 */
async function fixtureRoute(response: Response, agentName?: string) {
  const fixture = (await response
    .clone()
    .json()
    .catch(() => null)) as { agents: FixtureAgent[] } | null;
  if (!response.ok || !fixture) return response;
  const { agents } = fixture;
  if (agentName === undefined)
    return json({
      agents: agents.map(({ egress_services: _keys, ...agent }) => ({
        ...agent,
        services: agent.services.map(({ connected: _set, ...item }) => item),
      })),
    });
  const agent = agents.find((item) => item.agent_name === agentName)!;
  return json({
    connected: Object.fromEntries(
      agent.services.map((item) => [item.provider, item.connected ?? false]),
    ),
    egress_services: agent.egress_services ?? null,
  });
}

function installApi(overrides: Record<string, () => Promise<Response>> = {}) {
  const fixture =
    overrides["/api/connections"] ?? (async () => json(catalog([service])));
  vi.mocked(fetch).mockImplementation(async (input, options) => {
    const path = String(input);
    if (path === "/api/connections") return fixtureRoute(await fixture());
    if (overrides[path]) return overrides[path]();
    if (path === "/api/connections/matrix-account")
      return new Response(null, { status: 404 });
    if (path === "/api/connections/model-accounts")
      return json({ accounts: [] });
    const state = /^\/api\/connections\/agents\/([^/]+)\/state$/.exec(path);
    if (state)
      return fixtureRoute(await fixture(), decodeURIComponent(state[1]));
    if (path === "/api/connections/mcp/selection")
      return json({ enabled: false, agents: {} });
    if (path === "/api/connections/mcp/clients")
      return json({ enabled: false, clients: [] });
    if (path === "/api/connections/me")
      return json({
        matrix_user_id: "@bob:example.org",
        display_name: "Bob Builder",
        email: null,
        is_administrator: false,
        egress_enabled: true,
        dashboard_url: "/",
      });
    if (path === "/api/connections/agents/personal/mail/status")
      return json(status);
    if (path.endsWith("/disconnect")) {
      expect(options).toMatchObject({ method: "POST", body: "{}" });
      return json({ status: "disconnected", provider: "mail" });
    }
    throw new Error(`Unexpected request: ${path}`);
  });
}

/** How many times the page requested `path`. */
const requests = (path: string) =>
  vi.mocked(fetch).mock.calls.filter(([input]) => String(input) === path)
    .length;

async function expandAgent(name = "Personal assistant") {
  fireEvent.click(
    await screen.findByRole("button", { name: `Expand ${name}` }),
  );
}

beforeEach(() => {
  window.history.replaceState({}, "", "/connections");
  setSignedInUser("@bob:example.org");
  installApi();
});
afterEach(() => {
  cleanup();
  setSignedInUser(null);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("connections", () => {
  it("keeps service connections usable when MCP access is not provisioned", async () => {
    installApi({
      "/api/connections/mcp/selection": async () =>
        json({
          enabled: false,
          agents: {},
          unavailable_reason: "account_required",
        }),
    });
    render(<StandaloneConnectionsHost />);
    fireEvent.click(await screen.findByRole("link", { name: "External apps" }));
    expect(
      await screen.findByText(/MCP access isn't enabled for your account/),
    ).toBeVisible();
    fireEvent.click(screen.getByRole("link", { name: "Agents & tools" }));
    await expandAgent();
    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
    expect(
      screen.getByRole("region", { name: "Personal assistant" }),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Reload selection" }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("heading", { name: "Connected MCP clients" }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryAllByRole("checkbox", { name: /Expose .* through MCP/ }),
    ).toHaveLength(0);
  });

  it("keeps service connections usable alongside a retryable MCP failure", async () => {
    installApi({
      "/api/connections/mcp/selection": async () =>
        json({ detail: "Request timed out" }, 408),
    });
    render(<StandaloneConnectionsHost />);
    expect(
      await screen.findByText(/Could not load MCP selection/),
    ).toBeInTheDocument();
    await expandAgent();
    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
    expect(
      screen.getByRole("button", { name: "Reload selection" }),
    ).toBeEnabled();
    expect(
      screen.queryByText(/MCP access isn't enabled for your account/),
    ).not.toBeInTheDocument();
  });

  it("keeps agents collapsed and loads connections only after expansion", async () => {
    render(<StandaloneConnectionsHost />);
    expect(
      await screen.findByRole("region", { name: "Agent connections" }),
    ).toBeInTheDocument();
    const expand = screen.getByRole("button", {
      name: "Expand Personal assistant",
    });
    expect(expand).toHaveAttribute("aria-expanded", "false");
    expect(fetch).not.toHaveBeenCalledWith(
      "/api/connections/agents/personal/mail/status",
      expect.anything(),
    );
    fireEvent.click(expand);
    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
    expect(
      screen.getByRole("region", { name: "Personal assistant" }),
    ).toBeInTheDocument();
  });

  it("shows only the server's services without loading dashboard configuration", async () => {
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    expect(await screen.findByText("Mail")).toBeInTheDocument();
    expect(screen.getByText("Personal assistant")).toBeInTheDocument();
    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
    expect(
      screen.getByRole("radiogroup", { name: "Filter agents" }),
    ).toBeInTheDocument();
    expect(
      vi
        .mocked(fetch)
        .mock.calls.map(([url]) => String(url))
        .sort(),
    ).toEqual(
      [
        "/api/connections",
        "/api/connections/agents/personal/state",
        "/api/connections/agents/personal/mail/status",
        "/api/connections/mcp/selection",
        "/api/connections/me",
        "/api/connections/model-accounts",
        "/api/connections/matrix-account",
      ].sort(),
    );
  });

  it("loads statuses concurrently and isolates a failed provider", async () => {
    let finishMail!: (response: Response) => void;
    installApi({
      "/api/connections": async () =>
        json(
          catalog([
            service,
            {
              ...service,
              provider: "calendar",
              display_name: "Calendar",
              tools: ["calendar"],
            },
          ]),
        ),
      "/api/connections/agents/personal/mail/status": () =>
        new Promise((resolve) => {
          finishMail = resolve;
        }),
      "/api/connections/agents/personal/calendar/status": async () =>
        json({
          ...status,
          provider: "calendar",
          connected: true,
          account_label: "user@example.com",
        }),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    expect(
      await screen.findByRole("button", { name: /^Disconnect Calendar for / }),
    ).toBeEnabled();
    await act(async () =>
      finishMail(json({ detail: "Internal configuration details" }, 500)),
    );
    expect(
      await screen.findByText(/could not load.*status/i),
    ).toBeInTheDocument();
    expect(
      screen.queryByText("Internal configuration details"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /^Disconnect Calendar for / }),
    ).toBeEnabled();
  });

  it("keeps connection rows usable while the client list fails", async () => {
    installApi({
      "/api/connections/mcp/selection": async () =>
        json({ enabled: true, agents: {} }),
      "/api/connections/mcp/clients": async () =>
        json({ detail: "Sensitive server detail" }, 500),
    });

    render(<StandaloneConnectionsHost />);
    await expandAgent();

    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
    fireEvent.click(screen.getByRole("link", { name: "External apps" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load connected clients",
    );
    expect(
      screen.queryByText("Sensitive server detail"),
    ).not.toBeInTheDocument();
  });

  it("requires confirmation before disconnecting, then refreshes status", async () => {
    let connected = true;
    installApi({
      "/api/connections/agents/personal/mail/status": async () =>
        json({
          ...status,
          connected,
          account_label: connected ? "user@example.com" : null,
        }),
      "/api/connections/agents/personal/mail/disconnect": async () => {
        connected = false;
        return json({ status: "disconnected", provider: "mail" });
      },
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    fireEvent.click(
      await screen.findByRole("button", { name: /^Disconnect Mail for / }),
    );
    expect(connected).toBe(true);
    const dialog = screen.getByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Disconnect" }));
    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
    expect(connected).toBe(false);
  });

  it("offers reset confirmation for unreadable credentials before reconnecting", async () => {
    let resetRequired = true;
    installApi({
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, reset_required: resetRequired }),
      "/api/connections/agents/personal/mail/disconnect": async () => {
        resetRequired = false;
        return json({ status: "disconnected", provider: "mail" });
      },
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    fireEvent.click(
      await screen.findByRole("button", {
        name: /^Reset connection Mail for /,
      }),
    );
    fireEvent.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Reset connection",
      }),
    );
    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
  });

  it.each([undefined, "account_required"])(
    "completes service authorization via broadcast with MCP availability %s",
    async (unavailableReason) => {
      const broadcast = mockOAuthBroadcast();
      const popup = {
        closed: false,
        close: vi.fn(),
        location: { href: "about:blank" },
        document: document.implementation.createHTMLDocument(),
      };
      const open = vi
        .spyOn(window, "open")
        .mockReturnValue(popup as unknown as Window);
      let connected = false;
      installApi({
        "/api/connections/mcp/selection": async () =>
          json({
            enabled: false,
            agents: {},
            unavailable_reason: unavailableReason,
          }),
        "/api/connections/agents/personal/mail/status": async () =>
          json({ ...status, connected }),
        "/api/connections/agents/personal/mail/connect": async () => {
          expect(open).toHaveBeenCalledOnce();
          return json({
            provider: "mail",
            auth_url: "https://auth.example.com/start",
            completion_origin: window.location.origin,
            flow_id: "mail-flow",
          });
        },
      });
      render(<StandaloneConnectionsHost />);
      await expandAgent();
      fireEvent.click(
        await screen.findByRole("button", { name: /^Connect Mail for / }),
      );
      expect(open).toHaveBeenCalledOnce();
      await waitFor(() =>
        expect(popup.location.href).toBe("https://auth.example.com/start"),
      );
      connected = true;
      const statePath = "/api/connections/agents/personal/state";
      const stateReads = requests(statePath);
      act(() => broadcast.send("mail", "connected", "mail-flow"));
      expect(
        await screen.findByRole("button", { name: /^Disconnect Mail for / }),
      ).toBeEnabled();
      expect(requests(statePath)).toBe(stateReads + 1);
    },
  );

  it.each([
    [true, /^Disconnect Mail for /],
    [false, /^Connect Mail for /],
  ])(
    "reads the status once when the popup closes without answering, and treats connected=%s as the answer",
    async (connectedAfter, expectedButton) => {
      const broadcast = mockOAuthBroadcast();
      vi.spyOn(document, "hasFocus").mockReturnValue(true);
      const popup = {
        closed: false,
        close: vi.fn(),
        location: { href: "about:blank" },
        document: document.implementation.createHTMLDocument(),
      };
      vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
      let connected = false;
      let statusReads = 0;
      installApi({
        "/api/connections/agents/personal/mail/status": async () => {
          statusReads += 1;
          return json({ ...status, connected });
        },
        "/api/connections/agents/personal/mail/connect": async () =>
          json({
            provider: "mail",
            auth_url: "https://auth.example.com/start",
            completion_origin: window.location.origin,
            flow_id: "mail-flow",
          }),
      });
      render(<StandaloneConnectionsHost />);
      await expandAgent();
      fireEvent.click(
        await screen.findByRole("button", { name: /^Connect Mail for / }),
      );
      await waitFor(() =>
        expect(popup.location.href).toBe("https://auth.example.com/start"),
      );
      const readsBefore = statusReads;
      connected = connectedAfter;
      popup.closed = true;
      if (!connectedAfter)
        expect(await screen.findByRole("alert")).toHaveTextContent(
          "Authorization was cancelled.",
        );
      expect(
        await screen.findByRole("button", { name: expectedButton }),
      ).toBeEnabled();
      // One read to decide; a connection also reloads the portal's own status.
      if (connectedAfter)
        expect(statusReads - readsBefore).toBeGreaterThanOrEqual(1);
      else {
        expect(statusReads - readsBefore).toBe(1);
        // A COOP-severed popup can still finish after the watcher reported cancellation.
        connected = true;
        act(() => broadcast.send("mail", "connected", "mail-flow"));
        expect(
          await screen.findByRole("button", { name: /^Disconnect Mail for / }),
        ).toBeEnabled();
      }
    },
  );

  it("points an agent's toggle at its details only while they are shown", async () => {
    installApi();
    render(<StandaloneConnectionsHost />);
    const toggle = await screen.findByRole("button", {
      name: "Expand Personal assistant",
    });
    expect(toggle).not.toHaveAttribute("aria-controls");
    fireEvent.click(toggle);
    const opened = screen.getByRole("button", {
      name: "Collapse Personal assistant",
    });
    expect(
      document.getElementById(opened.getAttribute("aria-controls") ?? ""),
    ).not.toBeNull();
    fireEvent.click(opened);
    expect(
      screen.getByRole("button", { name: "Expand Personal assistant" }),
    ).not.toHaveAttribute("aria-controls");
  });

  it("shows an empty state for no configured services", async () => {
    installApi({
      "/api/connections": async () => json(catalog([])),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    expect(await screen.findByText(/no tools.*available/i)).toBeInTheDocument();
  });

  it("shows safe access errors without displaying backend details", async () => {
    installApi({
      "/api/connections": async () =>
        json({ detail: "Private internal details" }, 403),
    });
    render(<StandaloneConnectionsHost />);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /not available.*account/i,
    );
    expect(
      screen.queryByText("Private internal details"),
    ).not.toBeInTheDocument();
  });

  it("shows a safe error when an expired session returns an HTML page", async () => {
    installApi({
      "/api/connections": async () =>
        new Response("<html>Login required</html>"),
    });
    render(<StandaloneConnectionsHost />);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /could not read.*response/i,
    );
    expect(screen.queryByText(/<html>/)).not.toBeInTheDocument();
  });

  it("keeps an unavailable provider disabled and says why", async () => {
    installApi({
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, can_connect: false }),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeDisabled();
    expect(screen.getByText(clientSetupGuidance)).toBeInTheDocument();
    cleanup();

    installApi({
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, can_connect: false, service_account: true }),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    expect(
      await screen.findByText(
        "This service uses a shared service account, so there is no account to connect here.",
      ),
    ).toBeInTheDocument();
  });

  it.each([
    { detail: clientSetupGuidance, expected: clientSetupGuidance },
    {
      detail: registrationRefusedGuidance,
      expected: registrationRefusedGuidance,
    },
    {
      detail: "Could not start account connection",
      expected: "Could not start account connection",
    },
    {
      detail: undefined,
      expected: "Could not complete the request. Try again.",
    },
  ])(
    "shows '$expected' when Connect returns 503",
    async ({ detail, expected }) => {
      const popup = {
        closed: false,
        close: vi.fn(),
        document: document.implementation.createHTMLDocument(),
      };
      vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
      installApi({
        [`${mailPath}/connect`]: async () => json({ detail }, 503),
      });

      render(<StandaloneConnectionsHost />);
      await expandAgent();
      fireEvent.click(
        await screen.findByRole("button", { name: /^Connect Mail for / }),
      );

      expect(await screen.findByRole("alert")).toHaveTextContent(expected);
      expect(popup.close).toHaveBeenCalledOnce();
    },
  );

  it("closes an in-flight popup when the portal unmounts", async () => {
    const popup = {
      closed: false,
      close: vi.fn(),
      location: { href: "about:blank" },
      document: document.implementation.createHTMLDocument(),
    };
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    installApi({
      "/api/connections/agents/personal/mail/connect": () =>
        new Promise(() => {}),
    });
    const { unmount } = render(<StandaloneConnectionsHost />);
    await expandAgent();
    fireEvent.click(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    );
    expect(screen.getByRole("button", { name: "Cancel" })).toBeEnabled();
    unmount();
    await waitFor(() => expect(popup.close).toHaveBeenCalledOnce());
  });

  it("reviews the compatible Google services before opening a popup", async () => {
    const popup = {
      closed: false,
      close: vi.fn(),
      location: { href: "about:blank" },
      document: document.implementation.createHTMLDocument(),
    };
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    const google = (provider: string, display_name: string) => ({
      ...service,
      provider,
      display_name,
      tools: [provider],
      consent_group: { key: "google", display_name: "Google" },
      account_scope: "user_agent" as const,
    });
    let connected = false;
    const groupStatus = (provider: string) => async () =>
      json({ ...status, provider, connected });
    installApi({
      "/api/connections": async () =>
        json(
          catalog([
            google("google_calendar", "Google Calendar"),
            google("google_drive", "Google Drive"),
            google("google_sheets", "Google Sheets"),
          ]),
        ),
      "/api/connections/agents/personal/state": async () =>
        json({
          connected: {
            google_calendar: false,
            google_drive: connected,
            google_sheets: connected,
          },
          egress_services: null,
        }),
      "/api/connections/agents/personal/google_calendar/status": async () =>
        json({ ...status, provider: "google_calendar" }),
      "/api/connections/agents/personal/google_drive/status":
        groupStatus("google_drive"),
      "/api/connections/agents/personal/google_sheets/status":
        groupStatus("google_sheets"),
      "/api/connections/agents/personal/consent-groups/google/prepare":
        async () =>
          json({
            providers: {
              google_drive: "user_agent",
              google_sheets: "user_agent",
            },
          }),
      "/api/connections/agents/personal/consent-groups/google/connect":
        async () =>
          json({
            provider: "google_drive",
            auth_url: "https://auth.example.com/start",
            completion_origin: window.location.origin,
          }),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    fireEvent.click(
      await screen.findByRole("button", {
        name: "Check Google sign-in options for Personal assistant",
      }),
    );
    const review = await screen.findByRole("dialog");
    expect(review).toHaveTextContent(
      "Google Drive and Google Sheets for Personal assistant",
    );
    expect(review).toHaveTextContent(
      "Only you can use this account, and only on Personal assistant.",
    );
    expect(review).not.toHaveTextContent("Google Calendar");
    expect(window.open).not.toHaveBeenCalled();
    fireEvent.click(within(review).getByRole("button", { name: "Continue" }));
    expect(window.open).toHaveBeenCalledOnce();
    await waitFor(() =>
      expect(popup.location.href).toBe("https://auth.example.com/start"),
    );
    const start = vi
      .mocked(fetch)
      .mock.calls.find(([path]) =>
        String(path).endsWith("/consent-groups/google/connect"),
      );
    expect(JSON.parse(String(start?.[1]?.body))).toEqual({
      expected_providers: ["google_drive", "google_sheets"],
      expected_account_scopes: {
        google_drive: "user_agent",
        google_sheets: "user_agent",
      },
    });
    connected = true;
    act(() =>
      window.dispatchEvent(
        new MessageEvent("message", {
          origin: window.location.origin,
          source: popup as unknown as Window,
          data: {
            type: "mindroom-oauth",
            provider: "google_drive",
            status: "connected",
          },
        }),
      ),
    );
    expect(
      await screen.findByRole("button", {
        name: /^Disconnect Google Sheets for /,
      }),
    ).toBeEnabled();
    expect(
      screen.queryByRole("button", { name: /^Check Google sign-in options/ }),
    ).not.toBeInTheDocument();
  });
});

describe("shared agent connections", () => {
  it("refreshes other agents using the same account after disconnect", async () => {
    let connected = true;
    const sharedStatus = async () => json({ ...status, connected });
    installApi({
      "/api/connections": async () =>
        json({
          agents: [
            ...catalog([service]).agents,
            {
              agent_name: "research",
              agent_display_name: "Research Team",
              is_shared: true,
              managers: [],
              tools: catalog([service]).agents[0].tools,
              services: [service],
            },
          ],
        }),
      "/api/connections/agents/personal/mail/status": sharedStatus,
      "/api/connections/agents/research/mail/status": sharedStatus,
      "/api/connections/agents/research/mail/disconnect": async () => {
        connected = false;
        return json({ status: "disconnected", provider: "mail" });
      },
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    await expandAgent("Research Team");
    const personal = await screen.findByRole("region", {
      name: "Personal assistant",
    });
    const shared = await screen.findByRole("region", { name: "Research Team" });
    expect(
      await within(personal).findByRole("button", {
        name: /^Disconnect Mail for /,
      }),
    ).toBeEnabled();
    fireEvent.click(
      await within(shared).findByRole("button", {
        name: /^Disconnect Mail for /,
      }),
    );
    fireEvent.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Disconnect",
      }),
    );
    expect(
      await within(shared).findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
    expect(
      await within(personal).findByRole("button", {
        name: /^Connect Mail for /,
      }),
    ).toBeEnabled();
  });

  it("loads MCP client controls for a shared-only manager", async () => {
    installApi({
      "/api/connections/mcp/selection": async () =>
        json({ enabled: true, agents: {} }),
      "/api/connections/mcp/clients": async () =>
        json({ enabled: true, clients: [] }),
      "/api/connections": async () =>
        json({
          agents: [
            {
              agent_name: "research",
              agent_display_name: "Research Team",
              is_shared: true,
              managers: [],
              tools: catalog([service]).agents[0].tools,
              services: [service],
            },
          ],
        }),
      "/api/connections/agents/research/mail/status": async () => json(status),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent("Research Team");
    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
    fireEvent.click(screen.getByRole("link", { name: "External apps" }));
    expect(
      await screen.findByRole("heading", { name: "Connected MCP clients" }),
    ).toBeVisible();
  });

  it("keeps the same provider separate per agent and identifies shared disconnects", async () => {
    let sharedConnected = true;
    installApi({
      "/api/connections": async () =>
        json({
          agents: [
            ...catalog([service]).agents,
            {
              agent_name: "research",
              agent_display_name: "Research Team",
              is_shared: true,
              managers: [],
              tools: catalog([service]).agents[0].tools,
              services: [{ ...service, is_shared: true }],
            },
          ],
        }),
      "/api/connections/agents/research/mail/status": async () =>
        json({
          ...status,
          connected: sharedConnected,
          account_label: sharedConnected ? "team@example.org" : null,
        }),
      "/api/connections/agents/research/mail/disconnect": async () => {
        sharedConnected = false;
        return json({ status: "disconnected", provider: "mail" });
      },
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    await expandAgent("Research Team");
    const personal = await screen.findByRole("region", {
      name: "Personal assistant",
    });
    const shared = await screen.findByRole("region", { name: "Research Team" });
    expect(
      await within(personal).findByRole("button", {
        name: /^Connect Mail for /,
      }),
    ).toBeEnabled();
    expect(
      screen
        .getByRole("button", { name: "Collapse Research Team" })
        .closest("tr"),
    ).toHaveTextContent("Shared");
    fireEvent.click(
      await within(shared).findByRole("button", {
        name: /^Disconnect Mail for /,
      }),
    );
    const dialog = screen.getByRole("dialog");
    expect(dialog).toHaveTextContent(
      "This removes the saved Mail connection for Research Team.",
    );
    fireEvent.click(within(dialog).getByRole("button", { name: "Disconnect" }));
    expect(
      await within(shared).findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
    expect(sharedConnected).toBe(false);
    expect(
      within(personal).getByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
  });
});

it("does not call a requester-only connection on a shared agent shared", async () => {
  installApi({
    "/api/connections": async () =>
      json({
        agents: [
          {
            agent_name: "research",
            agent_display_name: "Research Team",
            is_shared: true,
            managers: [],
            tools: catalog([service]).agents[0].tools,
            services: [service],
          },
        ],
      }),
    "/api/connections/agents/research/mail/status": async () =>
      json({ ...status, connected: true }),
  });
  render(<StandaloneConnectionsHost />);
  await expandAgent("Research Team");
  fireEvent.click(
    await screen.findByRole("button", { name: /^Disconnect Mail for / }),
  );
  const dialog = screen.getByRole("dialog");
  expect(dialog).toHaveTextContent(
    "This removes the saved Mail connection for Research Team.",
  );
  expect(screen.queryByText(/shared with everyone/i)).toBeNull();
});

describe("MCP agent selection", () => {
  const selectionPath = "/api/connections/mcp/selection";
  const withTools = () => ({
    agents: [
      {
        ...catalog([service]).agents[0],
        tools: [
          ...catalog([service]).agents[0].tools,
          {
            name: "calculator",
            display_name: "Calculator",
            description: "Calculate numbers.",
            provider: null,
            icon: null,
            mcp_available: true,
          },
          {
            name: "matrix_message",
            display_name: "Matrix Message",
            description: "Send room messages.",
            provider: null,
            icon: null,
            mcp_available: false,
          },
        ],
      },
      {
        agent_name: "shared",
        agent_display_name: "Research Team",
        is_shared: true,
        managers: [],
        can_use: true,
        mcp_available: true,
        services: [],
        tools: [
          {
            name: "web",
            display_name: "Web Search",
            description: "Search the web.",
            provider: null,
            icon: null,
            mcp_available: true,
          },
        ],
      },
    ],
  });

  it("lists tools without browser sign-in and marks room-dependent tools", async () => {
    const user = userEvent.setup();
    installApi({ "/api/connections": async () => json(withTools()) });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    expect(screen.queryByText("Calculator")).not.toBeInTheDocument();
    const other = screen.getByRole("button", {
      name: "Other tools for Personal assistant",
    });
    expect(other).toHaveAttribute("aria-expanded", "false");
    expect(within(other).getByText("2")).toBeVisible();
    expect(within(other).getByText("No browser sign-in")).toBeVisible();
    other.focus();
    await user.keyboard("{Enter}");
    expect(other).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("Calculator")).toBeVisible();
    expect(screen.getByText("Matrix Message")).toBeInTheDocument();
    expect(screen.getByText("MindRoom only")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Connect Calculator" }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("columnheader", { name: "MCP gateway" }),
    ).not.toBeInTheDocument();
    await user.keyboard(" ");
    expect(other).toHaveFocus();
    expect(other).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByText("Calculator")).not.toBeInTheDocument();
  });

  it("reveals only matching other tools for a tool search", async () => {
    installApi({ "/api/connections": async () => json(withTools()) });
    render(<StandaloneConnectionsHost />);
    await screen.findByRole("button", { name: "Expand Personal assistant" });
    const search = screen.getByRole("searchbox", {
      name: "Search agents, tools, or services",
    });
    fireEvent.change(search, { target: { value: " CALCULATOR " } });
    await expandAgent();
    const disclosure = () =>
      screen.getByRole("button", {
        name: "Other tools for Personal assistant",
      });
    expect(disclosure()).toHaveAttribute("aria-expanded", "true");
    expect(within(disclosure()).getByText("1")).toBeVisible();
    expect(screen.getByText("Calculator")).toBeVisible();
    expect(screen.queryByText("Matrix Message")).not.toBeInTheDocument();
    expect(search).toHaveAttribute("placeholder", "Search…");

    fireEvent.change(search, { target: { value: "Personal assistant" } });
    expect(disclosure()).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByText("Calculator")).not.toBeInTheDocument();
    fireEvent.click(disclosure());
    expect(screen.getByText("Calculator")).toBeVisible();
    expect(screen.getByText("Matrix Message")).toBeVisible();
  });

  it("keeps individual tool choices separate per agent and supports all or off", async () => {
    let selected: Record<string, string[] | null> = { personal: null };
    const data = withTools();
    data.agents[1].tools = data.agents[0].tools.filter(
      (tool) => tool.provider === null,
    );
    installApi({ "/api/connections": async () => json(data) });
    const fallback = vi.mocked(fetch).getMockImplementation()!;
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      if (String(input) !== selectionPath) return fallback(input, options);
      if (options?.method === "POST")
        selected = JSON.parse(String(options.body)).agents;
      return json({ enabled: true, agents: selected });
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    await expandAgent("Research Team");
    for (const name of ["Personal assistant", "Research Team"]) {
      fireEvent.click(
        screen.getByRole("button", { name: `Other tools for ${name}` }),
      );
    }
    const personalTool = screen.getByRole("checkbox", {
      name: "Expose Calculator for Personal assistant through MCP",
    });
    const sharedTool = screen.getByRole("checkbox", {
      name: "Expose Calculator for Research Team through MCP",
    });
    const personal = screen.getByRole("checkbox", {
      name: "Expose Personal assistant through MCP",
    });
    expect(personalTool).toBeChecked();
    expect(sharedTool).not.toBeChecked();
    fireEvent.click(personalTool);
    await waitFor(() => expect(selected).toEqual({ personal: ["mail"] }));
    expect(personal).toHaveAttribute("aria-checked", "mixed");
    fireEvent.click(sharedTool);
    await waitFor(() =>
      expect(selected).toEqual({ personal: ["mail"], shared: ["calculator"] }),
    );
    expect(personalTool).not.toBeChecked();
    expect(sharedTool).toBeChecked();
    fireEvent.click(sharedTool);
    await waitFor(() => expect(selected).toEqual({ personal: ["mail"] }));
    fireEvent.click(personal);
    await waitFor(() => expect(selected).toEqual({ personal: null }));
    expect(personalTool).toBeChecked();
    fireEvent.click(personal);
    await waitFor(() => expect(selected).toEqual({}));
    expect(personalTool).not.toBeChecked();
    expect(
      screen.queryByRole("checkbox", { name: /Expose Matrix Message/ }),
    ).not.toBeInTheDocument();
  });

  it("filters by tool name, agent type, and MCP access without fetching hidden statuses", async () => {
    installApi({
      "/api/connections": async () => json(withTools()),
      [selectionPath]: async () =>
        json({ enabled: true, agents: { personal: null } }),
    });
    render(<StandaloneConnectionsHost />);
    await screen.findByRole("button", { name: "Expand Research Team" });
    const search = screen.getByRole("searchbox", {
      name: "Search agents, tools, or services",
    });
    const filter = within(
      screen.getByRole("radiogroup", { name: "Filter agents" }),
    );
    // Each agent's type is read with its button.
    expect(
      screen.getByRole("button", { name: "Expand Research Team" }),
    ).toHaveAccessibleDescription(/^Shared/);
    expect(
      screen.getByRole("button", { name: "Expand Personal assistant" }),
    ).toHaveAccessibleDescription(/^Personal/);
    // The count shows only while the search or filter leaves agents out.
    expect(screen.queryByText(/^Showing /)).toBeNull();
    fireEvent.change(search, { target: { value: "WEB SEARCH" } });
    expect(
      screen.queryByRole("button", { name: "Expand Personal assistant" }),
    ).not.toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Expand Research Team" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Showing 1 of 2 agents")).toBeInTheDocument();
    fireEvent.change(search, { target: { value: "" } });
    expect(screen.queryByText(/^Showing /)).toBeNull();
    fireEvent.click(filter.getByRole("radio", { name: "Personal" }));
    expect(
      screen.queryByRole("button", { name: "Expand Research Team" }),
    ).not.toBeInTheDocument();
    fireEvent.click(filter.getByRole("radio", { name: "Shared" }));
    expect(
      screen.queryByRole("button", { name: "Expand Personal assistant" }),
    ).not.toBeInTheDocument();
    fireEvent.click(filter.getByRole("radio", { name: "On MCP gateway" }));
    expect(
      screen.getByRole("button", { name: "Expand Personal assistant" }),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Expand Research Team" }),
    ).not.toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalledWith(
      "/api/connections/agents/personal/mail/status",
      expect.anything(),
    );
  });

  it.each(["constructor", "__proto__"])(
    "handles an agent named %s independently of object keys",
    async (name) => {
      const data = catalog([]);
      data.agents[0].agent_name = name;
      installApi({
        "/api/connections": async () => json(data),
        [selectionPath]: async () => json({ enabled: true, agents: {} }),
      });
      const fallback = vi.mocked(fetch).getMockImplementation()!;
      vi.mocked(fetch).mockImplementation(async (input, options) => {
        if (String(input) === selectionPath && options?.method === "POST") {
          const { agents } = JSON.parse(String(options.body));
          expect(Object.keys(agents)).toEqual([name]);
          expect(agents[name]).toBeNull();
          return json({ enabled: true, agents });
        }
        return fallback(input, options);
      });
      render(<StandaloneConnectionsHost />);
      expect(
        await screen.findByRole("button", {
          name: "Expand Personal assistant",
        }),
      ).toHaveAttribute("aria-expanded", "false");
      await expandAgent();
      const checkbox = screen.getByRole("checkbox", {
        name: "Expose Personal assistant through MCP",
      });
      expect(checkbox).not.toBeChecked();
      fireEvent.click(checkbox);
      await waitFor(() => expect(checkbox).toBeChecked());
    },
  );

  it("renders each toolkit separately while sharing one provider connection", async () => {
    const data = catalog([{ ...service, tools: ["mail", "contacts"] }]);
    data.agents[0].tools[1].display_name = "Contacts";
    installApi({ "/api/connections": async () => json(data) });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
    const grants = within(
      screen.getByRole("region", { name: "Personal assistant" }),
    );
    expect(grants.getByText("Mail")).toBeVisible();
    expect(grants.getByText("Contacts")).toBeVisible();
    expect(
      screen.getAllByRole("button", { name: /^Connect Mail for / }),
    ).toHaveLength(1);
    expect(
      vi
        .mocked(fetch)
        .mock.calls.filter(([url]) => String(url).endsWith("/mail/status")),
    ).toHaveLength(1);
  });

  it("saves one complete selection for all clients, including empty", async () => {
    let selected: Record<string, string[] | null> = { personal: null };
    installApi({ "/api/connections": async () => json(withTools()) });
    const fallback = vi.mocked(fetch).getMockImplementation()!;
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      if (String(input) !== selectionPath) return fallback(input, options);
      if (options?.method === "POST")
        selected = JSON.parse(String(options.body)).agents;
      return json({ enabled: true, agents: selected });
    });
    render(<StandaloneConnectionsHost />);
    fireEvent.click(await screen.findByRole("link", { name: "External apps" }));
    fireEvent.click(
      await screen.findByText("Personal assistant", { selector: "summary" }),
    );
    fireEvent.click(
      await screen.findByText("Research Team", { selector: "summary" }),
    );
    const personal = await screen.findByRole("checkbox", {
      name: "Expose Personal assistant through MCP",
    });
    const shared = screen.getByRole("checkbox", {
      name: "Expose Research Team through MCP",
    });
    expect(personal).toBeChecked();
    expect(shared).not.toBeChecked();
    expect(screen.getByText(/every connected MCP client/i)).toBeInTheDocument();
    fireEvent.click(shared);
    await waitFor(() => expect(shared).toBeChecked());
    expect(selected).toEqual({ personal: null, shared: null });
    fireEvent.click(personal);
    await waitFor(() => expect(personal).not.toBeChecked());
    fireEvent.click(shared);
    await waitFor(() => expect(shared).not.toBeChecked());
    expect(selected).toEqual({});
    fireEvent.click(screen.getByRole("link", { name: "Agents & tools" }));
    await expandAgent();
    expect(
      await screen.findByRole("button", { name: /^Connect Mail for / }),
    ).toBeEnabled();
  });

  it("serializes saves and retains saved state on failure", async () => {
    let finish!: (value: Response) => void;
    installApi({ "/api/connections": async () => json(withTools()) });
    const fallback = vi.mocked(fetch).getMockImplementation()!;
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      if (String(input) !== selectionPath) return fallback(input, options);
      if (options?.method === "POST")
        return new Promise((resolve) => {
          finish = resolve;
        });
      return json({ enabled: true, agents: { personal: null } });
    });
    render(<StandaloneConnectionsHost />);
    fireEvent.click(await screen.findByRole("link", { name: "External apps" }));
    fireEvent.click(
      await screen.findByText("Personal assistant", { selector: "summary" }),
    );
    fireEvent.click(
      await screen.findByText("Research Team", { selector: "summary" }),
    );
    const personal = await screen.findByRole("checkbox", {
      name: "Expose Personal assistant through MCP",
    });
    const shared = screen.getByRole("checkbox", {
      name: "Expose Research Team through MCP",
    });
    fireEvent.click(shared);
    expect(personal).toBeDisabled();
    expect(shared).toBeDisabled();
    await act(async () => finish(json({}, 500)));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /could not save.*selection/i,
    );
    expect(personal).toBeChecked();
    expect(shared).not.toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "Reload selection" }));
    await waitFor(() => expect(personal).toBeEnabled());
  });
});

describe("shared accounts on agent cards", () => {
  const sharedCatalog = (egress_services?: unknown[]) => ({
    agents: [
      {
        agent_name: "research",
        agent_display_name: "Research Team",
        is_shared: true,
        managers: [],
        can_use: true,
        services: [{ ...service, is_shared: true }],
        tools: catalog([service]).agents[0].tools,
        ...(egress_services ? { egress_services } : {}),
      },
    ],
  });
  const statusPath = "/api/connections/agents/research/mail/status";

  it("shows a connected shared account to its managers and to everyone else", async () => {
    for (const canManage of [true, false]) {
      installApi({
        "/api/connections": async () =>
          json({
            agents: [
              {
                ...sharedCatalog().agents[0],
                services: [
                  { ...service, is_shared: true, can_manage: canManage },
                ],
              },
            ],
          }),
        [statusPath]: async () =>
          json({
            ...status,
            connected: true,
            can_connect: canManage,
            account_label: "team@example.org",
          }),
      });
      const { unmount } = render(<StandaloneConnectionsHost />);
      await expandAgent("Research Team");
      expect(await screen.findByText("team@example.org")).toBeVisible();
      expect(
        screen.getByText("Shared with everyone using Research Team."),
      ).toBeVisible();
      unmount();
    }
  });

  describe("Connect", () => {
    const popup = {
      closed: false,
      close: vi.fn(),
      location: { href: "about:blank" },
      document: document.implementation.createHTMLDocument(),
    };
    beforeEach(() => {
      vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    });

    const renderShared = async (connectCalls: string[]) => {
      installApi({
        "/api/connections": async () => json(sharedCatalog()),
        [statusPath]: async () => json(status),
        "/api/connections/agents/research/mail/connect": async () => {
          connectCalls.push("connect");
          return new Promise(() => {});
        },
      });
      render(<StandaloneConnectionsHost />);
      await expandAgent("Research Team");
      fireEvent.click(
        await screen.findByRole("button", { name: /^Connect Mail for / }),
      );
      return screen.findByRole("dialog", { name: "Connect a shared account?" });
    };

    it("asks Connect a shared account? and only goes on after Continue", async () => {
      const connectCalls: string[] = [];
      const dialog = await renderShared(connectCalls);
      expect(
        within(dialog).getByText(
          "Everyone who uses Research Team will act as the Mail account you pick. Use a team account, not your personal one.",
        ),
      ).toBeVisible();
      expect(connectCalls).toEqual([]);

      fireEvent.click(within(dialog).getByRole("button", { name: "Continue" }));
      await waitFor(() => expect(connectCalls).toEqual(["connect"]));
    });

    it("sends nothing when the question is cancelled", async () => {
      const connectCalls: string[] = [];
      const dialog = await renderShared(connectCalls);
      fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      expect(connectCalls).toEqual([]);
      expect(window.open).not.toHaveBeenCalled();
    });

    it("does not ask for an agent's own account", async () => {
      const connectCalls: string[] = [];
      installApi({
        "/api/connections/agents/personal/mail/connect": async () => {
          connectCalls.push("connect");
          return new Promise(() => {});
        },
      });
      render(<StandaloneConnectionsHost />);
      await expandAgent();
      fireEvent.click(
        await screen.findByRole("button", { name: /^Connect Mail for / }),
      );
      await waitFor(() => expect(connectCalls).toEqual(["connect"]));
      expect(screen.queryByRole("dialog")).toBeNull();
    });
  });

  describe("naming who manages a shared agent", () => {
    const egressRow = credentialService({
      name: "openai",
      display_name: "OpenAI",
      description: "OpenAI API",
      is_shared: true,
      can_manage: false,
      configured: true,
      active_source: "key",
      key_configured: true,
    });
    const catalogWith = (
      agent: Record<string, unknown>,
      serviceChanges: Record<string, unknown> = {},
    ) => ({
      agents: [
        {
          ...sharedCatalog([egressRow]).agents[0],
          ...agent,
          services: [{ ...service, is_shared: true, ...serviceChanges }],
        },
      ],
    });
    const open = async (data: unknown) => {
      installApi({
        "/api/connections": async () => json(data),
        [statusPath]: async () => json({ ...status, can_connect: false }),
      });
      render(<StandaloneConnectionsHost />);
      await expandAgent("Research Team");
    };

    it("tells a non-manager beside the account which managers can change it", async () => {
      await open(
        catalogWith(
          { managers: ["@alice:example.org", "@mallory:example.org"] },
          { can_manage: false },
        ),
      );
      const note =
        "Only @alice:example.org and @mallory:example.org can change this shared account.";
      expect(await screen.findByText(note)).toBeVisible();
    });

    it("says administrators when no manager is named", async () => {
      await open(catalogWith({ managers: [] }, { can_manage: false }));
      expect(
        await screen.findByText(
          "Only administrators can change this shared account.",
        ),
      ).toBeVisible();
    });
  });

  it("lists every service of the agent that uses the provider when disconnecting", async () => {
    const egress = (name: string, display_name: string, provider: string) =>
      credentialService({
        name,
        display_name,
        description: "",
        configured: true,
        active_source: "oauth",
        oauth: oauthStatus({ provider, display_name: "Mail", connected: true }),
      });
    installApi({
      "/api/connections": async () =>
        json(
          withEgress([
            egress("mail_api", "Mail API", "mail"),
            egress("mail_labels", "Mail labels", "mail"),
            egress("calendar", "Calendar", "calendar"),
          ]),
        ),
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, connected: true }),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    const tools = await screen.findByRole("region", {
      name: "Personal assistant",
    });
    fireEvent.click(
      await within(tools).findByRole("button", {
        name: /^Disconnect Mail for /,
      }),
    );
    expect(
      within(
        screen.getByRole("dialog", { name: "Disconnect Mail?" }),
      ).getByText(
        "This removes the saved Mail connection for Personal assistant. These services stop working until an account is connected again: Mail API, Mail labels, and Mail.",
      ),
    ).toBeVisible();
  });
});

describe("agent table summary, search, and order", () => {
  const egress = (
    name: string,
    display_name: string,
    overrides: Partial<EgressCredentialService> = {},
  ) => credentialService({ name, display_name, description: "", ...overrides });
  const agentWith = (name: string, display_name: string, extra = {}) => ({
    ...catalog([service]).agents[0],
    agent_name: name,
    agent_display_name: display_name,
    ...extra,
  });
  const agentRow = (name: string) =>
    screen
      .getByRole("button", {
        name: new RegExp(`^(Expand|Collapse) ${name}$`),
      })
      .closest("tr")!;
  const statesLoaded = () =>
    waitFor(() => expect(screen.queryByText(/Checking accounts/)).toBeNull());
  const withCalculator = () => {
    const base = agentWith("personal", "Personal assistant");
    return {
      ...base,
      tools: [
        ...base.tools,
        {
          name: "calculator",
          display_name: "Calculator",
          description: "Calculate.",
          provider: null,
          icon: null,
          requires_room_context: false,
        },
      ],
    };
  };

  it("counts the accounts and keys that are set against all of them", async () => {
    installApi({
      "/api/connections": async () =>
        json({
          agents: [
            {
              ...withCalculator(),
              services: [{ ...service, connected: true }],
              egress_services: [
                egress("github", "GitHub", {
                  configured: true,
                  key_configured: true,
                  active_source: "key",
                }),
                egress("openai", "OpenAI"),
              ],
            },
          ],
        }),
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, connected: true }),
    });
    render(<StandaloneConnectionsHost />);
    // Mail's account and GitHub's key, before any status is read.
    await waitFor(() =>
      expect(agentRow("Personal assistant")).toHaveTextContent(
        "2 of 3 accounts and keys set",
      ),
    );
    await expandAgent();
    await screen.findByRole("button", { name: /^Disconnect Mail for / });
    expect(agentRow("Personal assistant")).toHaveTextContent(
      "2 of 3 accounts and keys set",
    );
  });

  it("counts only accounts while the agent shows no keys", async () => {
    installApi({
      "/api/connections": async () =>
        json({
          agents: [
            {
              ...withCalculator(),
              services: [{ ...service, connected: true }],
              egress_services: null,
            },
          ],
        }),
    });
    render(<StandaloneConnectionsHost />);
    await waitFor(() =>
      expect(agentRow("Personal assistant")).toHaveTextContent(
        "1 of 1 account set",
      ),
    );
    expect(agentRow("Personal assistant")).not.toHaveTextContent(/keys/);
  });

  it("counts only the tools of an agent with no accounts or keys to set", async () => {
    installApi({
      "/api/connections": async () =>
        json({
          agents: [
            agentWith("personal", "Personal assistant", {
              services: [],
              egress_services: null,
            }),
            agentWith("research", "Research Team", {
              services: [],
              egress_services: [],
            }),
          ],
        }),
    });
    render(<StandaloneConnectionsHost />);
    await screen.findByRole("button", { name: "Expand Personal assistant" });
    await statesLoaded();
    for (const name of ["Personal assistant", "Research Team"]) {
      expect(within(agentRow(name)).getByText("1 tool")).toBeInTheDocument();
      expect(
        within(agentRow(name)).getByText("No accounts or keys listed"),
      ).toBeVisible();
      expect(agentRow(name)).not.toHaveTextContent(/ of \d/);
    }
  });

  it("does not count a service that only limits paths as an account or a key", async () => {
    installApi({
      "/api/connections": async () =>
        json({
          agents: [
            {
              ...withCalculator(),
              services: [],
              egress_services: [
                egress("github", "GitHub", {
                  configured: true,
                  key_configured: true,
                  active_source: "key",
                }),
                egress("github-limited", "GitHub (a/b)", {
                  source: "user",
                  restrict_only: true,
                }),
              ],
            },
          ],
        }),
    });
    render(<StandaloneConnectionsHost />);
    await waitFor(() =>
      expect(agentRow("Personal assistant")).toHaveTextContent(
        "1 of 1 account or key set",
      ),
    );
  });

  it("counts an account as it is disconnected", async () => {
    let connected = true;
    installApi({
      "/api/connections": async () =>
        json({ agents: [{ ...withCalculator(), egress_services: [] }] }),
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, connected }),
      "/api/connections/agents/personal/mail/disconnect": async () => {
        connected = false;
        return json({ status: "disconnected", provider: "mail" });
      },
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    await waitFor(() =>
      expect(agentRow("Personal assistant")).toHaveTextContent(
        "1 of 1 account or key set",
      ),
    );
    fireEvent.click(
      await screen.findByRole("button", { name: /^Disconnect Mail for / }),
    );
    fireEvent.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Disconnect",
      }),
    );
    await waitFor(() =>
      expect(agentRow("Personal assistant")).toHaveTextContent(
        "0 of 1 account or key set",
      ),
    );
  });

  it("counts a connected account from the agent's state before the agent is opened, and lets a loaded status correct it", async () => {
    const connected = (agent: ReturnType<typeof withCalculator>) => ({
      ...agent,
      services: agent.services.map((item) => ({ ...item, connected: true })),
      egress_services: [],
    });
    installApi({
      "/api/connections": async () =>
        json({ agents: [connected(withCalculator())] }),
      // The account was disconnected elsewhere since the agent's state was read.
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, connected: false }),
    });
    render(<StandaloneConnectionsHost />);
    await waitFor(() =>
      expect(agentRow("Personal assistant")).toHaveTextContent(
        "1 of 1 account or key set",
      ),
    );
    await expandAgent();
    await waitFor(() =>
      expect(agentRow("Personal assistant")).toHaveTextContent(
        "0 of 1 account or key set",
      ),
    );
  });

  it("follows a refreshed state for an agent that was opened and closed, as after a disconnect through another agent", async () => {
    // Both agents use the requester's own Mail account.
    let connected = true;
    const agent = (name: string, display_name: string) =>
      agentWith(name, display_name, {
        services: [{ ...service, connected }],
        egress_services: [],
      });
    installApi({
      "/api/connections": async () =>
        json({
          agents: [
            agent("personal", "Personal assistant"),
            agent("research", "Research Team"),
          ],
        }),
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, connected }),
      "/api/connections/agents/research/mail/status": async () =>
        json({ ...status, connected }),
      "/api/connections/agents/research/mail/disconnect": async () => {
        connected = false;
        return json({ status: "disconnected", provider: "mail" });
      },
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    await screen.findByRole("button", { name: /^Disconnect Mail for / });
    fireEvent.click(
      screen.getByRole("button", { name: "Collapse Personal assistant" }),
    );
    await expandAgent("Research Team");
    fireEvent.click(
      await screen.findByRole("button", { name: /^Disconnect Mail for / }),
    );
    fireEvent.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Disconnect",
      }),
    );
    await waitFor(() =>
      expect(agentRow("Research Team")).toHaveTextContent(
        "0 of 1 account or key set",
      ),
    );
    // The closed agent cannot load its status again, so its refreshed state decides.
    await waitFor(() =>
      expect(agentRow("Personal assistant")).toHaveTextContent(
        "0 of 1 account or key set",
      ),
    );
  });

  it("shows the agents at once and their counts and keys once each agent's state arrives", async () => {
    let answer = (_response: Response) => {};
    installApi({
      "/api/connections/agents/personal/state": () =>
        new Promise((resolve) => {
          answer = resolve;
        }),
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, connected: true }),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    await screen.findByRole("button", { name: /^Disconnect Mail for / });
    const row = agentRow("Personal assistant");
    // Nothing says an account or key is missing before the state says so.
    expect(row).toHaveTextContent("Checking accounts…");
    expect(row).not.toHaveTextContent(/ of \d/);
    expect(
      screen.queryByRole("heading", { name: "API keys and accounts" }),
    ).toBeNull();

    answer(
      json({
        connected: { mail: true },
        egress_services: [
          egress("github", "GitHub", {
            configured: true,
            key_configured: true,
            active_source: "key",
          }),
        ],
      }),
    );

    await waitFor(() =>
      expect(row).toHaveTextContent("2 of 2 accounts and keys set"),
    );
    expect(
      screen.getByRole("heading", { name: "API keys and accounts" }),
    ).toBeInTheDocument();
    expect(requests("/api/connections")).toBe(1);
  });

  const keyed = () => [
    egress("github", "GitHub", {
      configured: true,
      key_configured: true,
      active_source: "key",
    }),
  ];

  it("says it could not check the accounts of an agent whose state cannot load", async () => {
    installApi({
      "/api/connections/agents/personal/state": async () =>
        json({ detail: "unavailable" }, 500),
    });
    render(<StandaloneConnectionsHost />);
    await waitFor(() =>
      expect(agentRow("Personal assistant")).toHaveTextContent(
        "Could not check accounts",
      ),
    );
    expect(agentRow("Personal assistant")).not.toHaveTextContent(/ of \d/);
  });

  it("keeps an agent's last state, keys included, when reloading it fails", async () => {
    let stateRequests = 0;
    let connected = true;
    installApi({
      "/api/connections/agents/personal/state": async () => {
        stateRequests += 1;
        return stateRequests === 1
          ? json({ connected: { mail: true }, egress_services: keyed() })
          : json({ detail: "restarting" }, 503);
      },
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, connected }),
      "/api/connections/agents/personal/mail/disconnect": async () => {
        connected = false;
        return json({ status: "disconnected", provider: "mail" });
      },
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    const row = agentRow("Personal assistant");
    await waitFor(() =>
      expect(row).toHaveTextContent("2 of 2 accounts and keys set"),
    );
    fireEvent.click(
      await screen.findByRole("button", { name: /^Disconnect Mail for / }),
    );
    await pressInDialog("Disconnect");

    await waitFor(() => expect(stateRequests).toBe(2));
    // The card's own status says Mail is gone; the key still comes from the last state.
    await waitFor(() =>
      expect(row).toHaveTextContent("1 of 2 accounts and keys set"),
    );
    expect(
      screen.getByRole("heading", { name: "API keys and accounts" }),
    ).toBeInTheDocument();
  });

  it("keeps a card's status that arrives before its agent's state", async () => {
    let answer = (_response: Response) => {};
    installApi({
      "/api/connections/agents/personal/state": () =>
        new Promise((resolve) => {
          answer = resolve;
        }),
      // The account was disconnected after the agent's state was read.
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, connected: false }),
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    await screen.findByRole("button", { name: /^Connect Mail for / });

    answer(json({ connected: { mail: true }, egress_services: keyed() }));

    await waitFor(() =>
      expect(agentRow("Personal assistant")).toHaveTextContent(
        "1 of 2 accounts and keys set",
      ),
    );
  });

  it("keeps a card's status over an agent state that was requested before it arrived", async () => {
    let stateRequests = 0;
    let answerReload = (_response: Response) => {};
    let connected = true;
    installApi({
      "/api/connections/agents/personal/state": () => {
        stateRequests += 1;
        if (stateRequests === 1)
          return Promise.resolve(
            json({ connected: { mail: true }, egress_services: [] }),
          );
        return new Promise((resolve) => {
          answerReload = resolve;
        });
      },
      "/api/connections/agents/personal/mail/status": async () =>
        json({ ...status, connected }),
      "/api/connections/agents/personal/mail/disconnect": async () => {
        connected = false;
        return json({ status: "disconnected", provider: "mail" });
      },
    });
    render(<StandaloneConnectionsHost />);
    await expandAgent();
    const row = agentRow("Personal assistant");
    await waitFor(() =>
      expect(row).toHaveTextContent("1 of 1 account or key set"),
    );
    fireEvent.click(
      await screen.findByRole("button", { name: /^Disconnect Mail for / }),
    );
    await pressInDialog("Disconnect");
    await screen.findByRole("button", { name: /^Connect Mail for / });
    await waitFor(() => expect(stateRequests).toBe(2));

    // The reloaded state was read before the card's status and still says Mail is connected.
    answerReload(json({ connected: { mail: true }, egress_services: keyed() }));

    await waitFor(() =>
      expect(row).toHaveTextContent("1 of 2 accounts and keys set"),
    );
  });

  it("loads every agent's state, at most six at a time", async () => {
    const names = Array.from({ length: 10 }, (_, index) => `agent${index}`);
    const requested: string[] = [];
    const answers: (() => void)[] = [];
    let inFlight = 0;
    let most = 0;
    installApi({
      "/api/connections": async () =>
        json({ agents: names.map((name) => agentWith(name, name)) }),
      ...Object.fromEntries(
        names.map((name) => [
          `/api/connections/agents/${name}/state`,
          () => {
            requested.push(name);
            inFlight += 1;
            most = Math.max(most, inFlight);
            return new Promise<Response>((resolve) =>
              answers.push(() => {
                inFlight -= 1;
                resolve(
                  json({ connected: { mail: true }, egress_services: null }),
                );
              }),
            );
          },
        ]),
      ),
    });
    render(<StandaloneConnectionsHost />);
    await waitFor(() => expect(requested).toHaveLength(6));
    for (const _name of names) {
      await waitFor(() => expect(answers.length).toBeGreaterThan(0));
      await act(async () => answers.shift()!());
    }

    expect(requested).toEqual(names);
    expect(most).toBe(6);
    for (const name of names)
      await waitFor(() =>
        expect(agentRow(name)).toHaveTextContent("1 of 1 account set"),
      );
  });

  const twoAgents = () => ({
    agents: [
      {
        ...agentWith("research", "Research Team"),
        egress_services: [
          egress("billing", "Billing API", {
            rules: [
              { host: "billing.example.com", port: null, path_prefix: "/" },
            ],
          }),
        ],
      },
      {
        ...agentWith("writer", "Writer"),
        services: [],
        tools: [],
        egress_services: [],
      },
    ],
  });
  const search = (text: string) =>
    fireEvent.change(
      screen.getByRole("searchbox", {
        name: "Search agents, tools, or services",
      }),
      { target: { value: text } },
    );
  const shown = () =>
    screen
      .getAllByRole("button", { name: /^(Expand|Collapse) / })
      .map((button) => button.getAttribute("aria-label"));

  it.each([
    ["a service's display name", "billing api"],
    ["a service's name", "billing"],
    ["a rule's host", "BILLING.example.com"],
    ["an account's display name", "Mail"],
  ])("search finds an agent by %s", async (_what, text) => {
    installApi({ "/api/connections": async () => json(twoAgents()) });
    render(<StandaloneConnectionsHost />);
    await screen.findByRole("button", { name: "Expand Research Team" });
    await statesLoaded();
    expect(shown()).toEqual(["Expand Research Team", "Expand Writer"]);
    search(text);
    expect(shown()).toEqual(["Expand Research Team"]);
    search("nothing like this");
    expect(screen.getByText("No agents match your search.")).toBeVisible();
  });

  it("keeps the agents in the order the API sends them", async () => {
    const order = ["zeta", "alpha", "mid"];
    installApi({
      "/api/connections": async () =>
        json({
          agents: [
            ...order.map((name) => agentWith(name, name.toUpperCase())),
          ].map((agent, index) =>
            // The personal agent is not first, and an agent with a key is not moved up.
            index === 2
              ? {
                  ...agent,
                  egress_services: [egress("k", "Key", { configured: true })],
                }
              : agent,
          ),
        }),
    });
    render(<StandaloneConnectionsHost />);
    await screen.findByRole("button", { name: "Expand ZETA" });
    expect(shown()).toEqual(["Expand ZETA", "Expand ALPHA", "Expand MID"]);
    fireEvent.click(screen.getByRole("button", { name: "Expand MID" }));
    expect(shown()).toEqual(["Expand ZETA", "Expand ALPHA", "Collapse MID"]);
  });

  it("falls back to the agent's icon without a word when its picture is a 204", async () => {
    const consoleError = vi
      .spyOn(console, "error")
      .mockImplementation(() => {});
    const consoleWarn = vi.spyOn(console, "warn").mockImplementation(() => {});
    installApi({ "/api/connections": async () => json(twoAgents()) });
    render(<StandaloneConnectionsHost />);
    const button = await screen.findByRole("button", {
      name: "Expand Research Team",
    });
    // An empty 204 body is a broken image to the browser.
    fireEvent.error(button.querySelector("img")!);
    expect(button.querySelector("img")).toBeNull();
    expect(button.querySelector("svg.lucide-user-round")).not.toBeNull();
    expect(consoleError).not.toHaveBeenCalled();
    expect(consoleWarn).not.toHaveBeenCalled();
  });
});
