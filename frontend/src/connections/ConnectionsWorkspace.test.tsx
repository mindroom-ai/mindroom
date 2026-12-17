import { type MouseEvent, useState } from "react";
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
import { afterEach, expect, it, vi } from "vitest";
import {
  ConnectionsWorkspace,
  type ConnectionsIdentity,
  type ConnectionsView,
  type ConnectionsWorkspaceProps,
} from "./library";
import {
  credentialService,
  oauthStatus,
  personal,
  presets,
  presetsReady,
  validation,
} from "@/test/egressServiceTestKit";
import type { ConnectionsRequest } from "./request";
import type {
  AgentConnections,
  ConnectionService,
  ContactsPage,
  EgressCredentialAgent,
  EgressCredentialService,
  ModelAccount,
} from "./types";

const api = "/api/connections";
const identity: ConnectionsIdentity = {
  matrix_user_id: "@reader:example.test",
  display_name: "Reader",
  email: null,
  is_administrator: true,
  egress_enabled: false,
  contacts_enabled: false,
  dashboard_url: "/dashboard",
};
const agent: AgentConnections = {
  agent_name: "reader",
  agent_display_name: "Reader agent",
  is_shared: false,
  can_use: true,
  managers: [],
  mcp_available: true,
  services: [],
  tools: [
    {
      name: "notes",
      display_name: "Notes",
      description: "Find notes",
      provider: null,
      icon: null,
      mcp_available: true,
    },
  ],
};
const json = (value: unknown, status = 200) =>
  new Response(JSON.stringify(value), { status });
const keyAgent = (
  services: EgressCredentialService[] = [],
): EgressCredentialAgent => ({
  agent_name: agent.agent_name,
  agent_display_name: agent.agent_display_name,
  can_manage: true,
  shared: false,
  scope: "user_agent",
  scope_agents: [],
  managers: [],
  services,
  inactive_services: [],
});
type Answer = (
  path: string,
  init: Parameters<ConnectionsRequest>[1],
) => Response | Promise<Response>;
function hostRequest(answer: Answer): ConnectionsRequest {
  return async (path, init, read) => {
    const response = await answer(path, init);
    return read(response);
  };
}
function workspaceProps(answer: Answer): ConnectionsWorkspaceProps {
  return {
    identity,
    backendOrigin: "https://gateway.example.test",
    request: hostRequest(answer),
    view: "overview",
    navigate: vi.fn(),
    onBack: vi.fn(),
  };
}
function baseResponse(path: string): Response {
  if (path === api) return json({ agents: [agent] });
  if (path === `${api}/mcp/selection`)
    return json({ enabled: false, agents: {} });
  if (path === `${api}/model-accounts`) return json({ accounts: [] });
  if (path.endsWith("/state"))
    return json({ connected: {}, egress_services: [] });
  if (path.endsWith("/avatar")) return new Response(null, { status: 204 });
  throw new Error(`Unexpected request: ${path}`);
}
function RoutedWorkspace({ props }: { props: ConnectionsWorkspaceProps }) {
  const [[view, agentName], go] = useState<[ConnectionsView, string?]>([
    props.view,
    props.agentName,
  ]);
  return (
    <ConnectionsWorkspace
      {...props}
      view={view}
      agentName={agentName}
      navigate={(next, name) => go([next, name])}
    />
  );
}
const rail = () =>
  within(screen.getByRole("navigation", { name: "Connections sections" }));

function phoneSectionPicker() {
  const picker = screen.getByRole("button", { name: "Connections sections" });
  // jsdom supplies no viewport or anchor rect, so Popper would hide a detached menu.
  vi.spyOn(document.documentElement, "clientWidth", "get").mockReturnValue(500);
  vi.spyOn(document.documentElement, "clientHeight", "get").mockReturnValue(
    660,
  );
  vi.spyOn(picker, "getBoundingClientRect").mockReturnValue(
    new DOMRect(132, 8, 356, 44),
  );
  return picker;
}

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  document.documentElement.removeAttribute("dir");
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("opens the real agent search by default in a wide Connections pane", async () => {
  const answer = vi.fn(baseResponse);
  const props = {
    ...workspaceProps(answer),
    browserAction: <button type="button">Open in browser</button>,
  };
  render(<ConnectionsWorkspace {...props} />);

  const search = await screen.findByRole("searchbox", {
    name: /Search agents/,
  });
  expect(
    rail().getByRole("button", { name: "Agents & tools" }),
  ).toHaveAttribute("aria-current", "page");
  expect(
    rail().queryByRole("button", { name: /Overview/ }),
  ).not.toBeInTheDocument();
  expect(screen.getByText(identity.matrix_user_id)).toBeVisible();
  expect(screen.getByRole("button", { name: "Open in browser" })).toBeVisible();
  expect(answer.mock.calls.filter(([path]) => path === api)).toHaveLength(1);
  fireEvent.change(search, { target: { value: "orchard" } });
  expect(screen.getByText("No agents match your search.")).toBeVisible();
});

it("opens the agent directory immediately and lets an RTL phone choose a section by keyboard", async () => {
  resizeWorkspace(500);
  document.documentElement.dir = "rtl";
  const user = userEvent.setup();
  const answer = (path: string) =>
    path === `${api}/mcp/selection`
      ? json({ enabled: true, agents: {} })
      : baseResponse(path);
  const props = {
    ...workspaceProps(answer),
    browserAction: <button type="button">Open in browser</button>,
    serverPicker: (
      <select aria-label="Server" defaultValue="gateway">
        <option value="gateway">Gateway</option>
        <option value="other">Other gateway</option>
      </select>
    ),
  };
  render(<RoutedWorkspace props={props} />);

  const pane = screen.getByRole("region", { name: "Connections" });
  const search = await within(pane).findByRole("searchbox", {
    name: /Search agents/,
  });
  expect(search).toBeVisible();
  expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
  expect(screen.getByRole("heading", { name: "Agents & tools" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Open in browser" })).toBeVisible();
  const server = screen.getByRole("combobox", { name: "Server" });
  expect(
    within(server).getByRole("option", { name: "Other gateway" }),
  ).toBeEnabled();

  const picker = phoneSectionPicker();
  expect(picker).toHaveAccessibleDescription("Agents & tools");
  expect(picker).not.toHaveTextContent("Agents & tools");
  picker.focus();
  await user.keyboard("{ArrowDown}");
  const menu = screen.getByRole("menu", { name: "Connections sections" });
  expect(menu).toHaveAttribute("dir", "rtl");
  expect(menu.closest("[data-connections-overlays]")).not.toBeNull();
  expect(
    within(menu).getByRole("menuitemradio", { name: "Agents & tools" }),
  ).toBeChecked();
  await user.keyboard("{Escape}");
  await waitFor(() => expect(picker).toHaveFocus());
  expect(menu).not.toBeInTheDocument();

  await user.keyboard("{ArrowDown}{End}{Enter}");
  expect(picker).toHaveAttribute("aria-expanded", "false");
  expect(screen.getByRole("heading", { name: "External apps" })).toHaveFocus();
  expect(picker).toHaveAccessibleDescription("External apps");
  const back = screen.getByRole("button", { name: "Back to Connections" });
  fireEvent.click(back);
  expect(screen.getByRole("heading", { name: "Agents & tools" })).toHaveFocus();
  expect(await within(pane).findByRole("searchbox")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Back to chat" }));
  expect(props.onBack).toHaveBeenCalledOnce();
});

it("keeps an unavailable phone deep link readable and lets the user leave it", async () => {
  resizeWorkspace(500);
  const user = userEvent.setup();
  render(
    <RoutedWorkspace
      props={{ ...workspaceProps(baseResponse), view: "keys" }}
    />,
  );

  expect(screen.getByRole("alert")).toHaveTextContent(
    "This section is not available for your account on this server.",
  );
  expect(screen.getByRole("heading", { name: "Agent Keys" })).toBeVisible();
  const picker = phoneSectionPicker();
  expect(picker).toHaveAccessibleDescription("Agent Keys");
  const menu = () =>
    within(screen.getByRole("menu", { name: "Connections sections" }));
  await user.click(picker);
  expect(
    menu().getByRole("menuitemradio", { name: "Agent Keys" }),
  ).toBeChecked();
  await user.click(
    menu().getByRole("menuitemradio", { name: "Agents & tools" }),
  );
  expect(screen.getByRole("heading", { name: "Agents & tools" })).toHaveFocus();
  await user.click(picker);
  expect(
    menu().queryByRole("menuitemradio", { name: "Agent Keys" }),
  ).toBeNull();
  await user.keyboard("{Escape}");
  expect(await screen.findByRole("searchbox")).toBeVisible();
});

it("keeps the agent linked from Contacts in view until its scope is cleared", async () => {
  resizeWorkspace(1100);
  const you = {
    kind: "agent" as const,
    id: "reader",
    owner: identity.matrix_user_id,
    display_name: "Reader agent",
  };
  const contacts: ContactsPage = {
    agents: [
      {
        agent_name: you.id,
        configured_rules: [],
        judged: false,
        tool_choices: [
          {
            name: "notes",
            display_name: "Notes",
            provider: "notes",
            shared_account: false,
            reach: "none",
          },
        ],
      },
    ],
    contacts: [
      {
        id: "contact",
        status: "active",
        side: "target",
        you,
        other: {
          kind: "remote_agent",
          id: "@neighbor:example.test",
          owner: null,
          display_name: "Neighbor",
        },
        reason: "Find notes",
        room_id: "!notes:example.test",
        rules: null,
        effective_tools: ["notes"],
        requested_at: null,
        decided_at: null,
      },
    ],
  };
  const props = workspaceProps((path) => {
    if (path === `${api}/contacts`) return json(contacts);
    if (path.endsWith("/state"))
      return json({ connected: { notes: false }, egress_services: null });
    return baseResponse(path);
  });
  render(
    <RoutedWorkspace
      props={{ ...props, identity: { ...identity, contacts_enabled: true } }}
    />,
  );
  await screen.findByRole("button", { name: "Expand Reader agent" });
  expect(screen.queryByRole("main")).not.toBeInTheDocument();
  const pane = screen.getByRole("region", { name: "Connections" });
  // jsdom has no layout. Simulate the scroll of the offscreen target row.
  vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(function (
    this: HTMLElement,
  ) {
    if (within(this).queryByRole("button", { name: "Collapse Reader agent" }))
      pane.scrollTop = 480;
  });
  pane.scrollTop = 120;
  fireEvent.click(rail().getByRole("button", { name: "Contacts" }));
  expect(pane.scrollTop).toBe(0);
  const connect = await screen.findByRole("button", { name: "Connect it" });
  await act(async () => {
    fireEvent.click(connect);
  });
  expect(
    screen.getByRole("button", { name: "Collapse Reader agent" }),
  ).toBeVisible();
  expect(screen.getByRole("heading", { name: "Agents & tools" })).toHaveFocus();
  expect(pane.scrollTop).toBe(480);
  resizeWorkspace(500);
  expect(pane.scrollTop).toBe(480);
  resizeWorkspace(1100);
  expect(pane.scrollTop).toBe(480);

  fireEvent.click(rail().getByRole("button", { name: "Agents & tools" }));
  expect(
    screen.getByRole("button", { name: "Expand Reader agent" }),
  ).toBeVisible();
  expect(pane.scrollTop).toBe(0);
});

it.each(["disabled", "account_required"] as const)(
  "shows the read-only External apps notice only when configured (%s)",
  async (availability) => {
    const answer = vi.fn<Answer>((path) => {
      if (path !== `${api}/mcp/selection`) return baseResponse(path);
      return json({
        enabled: false,
        agents: {},
        ...(availability === "account_required" && {
          unavailable_reason: availability,
        }),
      });
    });
    await act(async () => {
      render(<RoutedWorkspace props={workspaceProps(answer)} />);
    });
    const name = "External apps";
    if (availability === "disabled") {
      expect(rail().queryByRole("button", { name })).not.toBeInTheDocument();
      return;
    }
    fireEvent.click(rail().getByRole("button", { name }));
    expect(screen.getByRole("alert")).toHaveTextContent(
      "MCP access isn't enabled for your account",
    );
    expect(
      screen.queryByRole("region", { name: "Tool access" }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("region", { name: "MindRoom MCP gateway" }),
    ).not.toBeInTheDocument();
    expect(answer.mock.calls.filter(([path]) => path === api)).toHaveLength(1);
    expect(
      answer.mock.calls.some(
        ([path, init]) =>
          path === `${api}/mcp/clients` || init.method === "POST",
      ),
    ).toBe(false);
  },
);

it.each([true, false])(
  "reloads the selection in Agents & tools after a rejected write (gateway enabled: %s)",
  async (enabled) => {
    const selectionPath = `${api}/mcp/selection`;
    let selection = { enabled: true, agents: enabled ? {} : { reader: null } };
    const answer = vi.fn<Answer>((path, init) => {
      if (path !== selectionPath) return baseResponse(path);
      if (init.method === "POST") return json({ detail: "Unauthorized" }, 401);
      return json(selection);
    });
    render(<ConnectionsWorkspace {...workspaceProps(answer)} />);

    const workspace = within(
      screen.getByRole("region", { name: "Connections" }),
    );
    fireEvent.click(
      await workspace.findByRole("button", { name: "Expand Reader agent" }),
    );
    const choice = await workspace.findByRole("checkbox", {
      name: "Expose Reader agent through MCP",
    });
    const filter = within(
      workspace.getByRole("radiogroup", { name: "Filter agents" }),
    );
    const exposed = filter.getByRole("radio", { name: "On MCP gateway" });
    if (!enabled) fireEvent.click(exposed);
    fireEvent.click(choice);
    expect(await workspace.findByRole("alert")).toHaveTextContent(
      /could not save MCP selection/i,
    );
    expect(choice).toHaveAttribute("aria-checked", String(!enabled));
    expect(choice).toBeDisabled();

    selection = { enabled, agents: enabled ? { reader: null } : {} };
    fireEvent.click(
      workspace.getByRole("button", { name: "Reload selection" }),
    );
    if (enabled) {
      await waitFor(() => {
        expect(choice).toBeChecked();
        expect(choice).toBeEnabled();
      });
    } else {
      await waitFor(() => expect(exposed).not.toBeInTheDocument());
      expect(filter.getByRole("radio", { name: "All" })).toBeChecked();
      expect(
        workspace.getByRole("button", { name: "Collapse Reader agent" }),
      ).toBeVisible();
    }
    expect(workspace.queryByRole("alert")).not.toBeInTheDocument();
    expect(
      workspace.getByRole("heading", { name: "Agents & tools" }),
    ).toBeVisible();
    expect(
      answer.mock.calls
        .filter(([path]) => path === selectionPath)
        .map(([, init]) => init.method),
    ).toEqual(["GET", "POST", "GET"]);
  },
);

it("distinguishes same-name agents when granting external app access and revoking a client", async () => {
  let selected = {};
  let clients = [
    {
      id: "sample",
      client_name: "Notes desktop",
      redirect_uri: null,
      created_at: null,
      last_used_at: null,
      idle_expires_at: 2000000000,
      expires_at: 2100000000,
    },
  ];
  const props = workspaceProps((path, init) => {
    if (path === api)
      return json({
        agents: [agent, { ...agent, agent_name: "other_reader" }],
      });
    if (path === `${api}/mcp/selection`) {
      if (init.method === "POST") selected = JSON.parse(init.body!).agents;
      return json({ enabled: true, agents: selected });
    }
    if (path === `${api}/mcp/clients/sample/revoke`) {
      clients = [];
      return new Response(null, { status: 204 });
    }
    if (path === `${api}/mcp/clients`) return json({ enabled: true, clients });
    return baseResponse(path);
  });
  render(<RoutedWorkspace props={props} />);
  fireEvent.click(await rail().findByRole("button", { name: /External apps/ }));
  expect(
    await screen.findByText(
      /codex mcp add mindroom --url 'https:\/\/gateway\.example\.test\/mcp'/,
    ),
  ).toBeVisible();
  const summary = { selector: "summary" };
  fireEvent.click(await screen.findByText("Reader agent (reader)", summary));
  fireEvent.click(screen.getByText("Reader agent (other_reader)", summary));
  const other = screen.getByRole("checkbox", {
    name: "Expose Reader agent (other_reader) through MCP",
  });
  const choice = await screen.findByRole("checkbox", {
    name: "Expose Notes for Reader agent (reader) through MCP",
  });
  fireEvent.click(choice);
  expect(selected).toEqual({ reader: ["notes"] });
  await waitFor(() => expect(other).toBeEnabled());
  fireEvent.click(other);
  expect(selected).toEqual({ reader: ["notes"], other_reader: null });
  fireEvent.click(
    await screen.findByRole("button", { name: "Disconnect Notes desktop" }),
  );
  expect(await screen.findByText("No clients are connected.")).toBeVisible();
  expect(
    rail().queryByRole("button", {
      name: /Model accounts|Agent Keys|Contacts/,
    }),
  ).not.toBeInTheDocument();
  expect(
    screen.queryByRole("link", { name: "Dashboard" }),
  ).not.toBeInTheDocument();
  expect(fetch).not.toHaveBeenCalled();
});

it("drops a late avatar when the backend changes without loading it through the document", async () => {
  let resolveAvatar!: (response: Response) => void;
  let previousSignal: AbortSignal | null | undefined;
  const create = vi.spyOn(URL, "createObjectURL");
  const props = workspaceProps((path, init) => {
    if (!path.endsWith("/avatar")) return baseResponse(path);
    previousSignal = init.signal;
    return new Promise<Response>((resolve) => {
      resolveAvatar = resolve;
    });
  });
  const { rerender } = render(
    <ConnectionsWorkspace {...props} view="agents" />,
  );
  await screen.findByRole("button", { name: "Expand Reader agent" });
  expect(previousSignal?.aborted).toBe(false);
  rerender(
    <ConnectionsWorkspace
      {...workspaceProps(baseResponse)}
      backendOrigin="https://other.example.test"
      view="agents"
    />,
  );
  expect(previousSignal?.aborted).toBe(true);
  await act(async () =>
    resolveAvatar(
      new Response("invented picture", {
        headers: { "Content-Type": "image/png" },
      }),
    ),
  );
  expect(create).not.toHaveBeenCalled();
  expect(fetch).not.toHaveBeenCalled();
});

it("keeps two account challenges independent and hands a trusted browser link to the host on click", async () => {
  const account = (connection: string): ModelAccount => ({
    provider: "codex",
    connection,
    display_name: `${connection} Codex`,
    models: [`${connection} model`],
    connected: false,
    has_credentials: false,
    plan_type: null,
    challenge: null,
  });
  const modelPath = `${api}/model-accounts`;
  const onExternalLink = vi.fn<
    NonNullable<ConnectionsWorkspaceProps["onExternalLink"]>
  >((event) => event.preventDefault());
  const props = workspaceProps((path) => {
    if (path === modelPath)
      return json({ accounts: [account("blue"), account("green")] });
    if (path.endsWith("/connect")) {
      const parts = path.split("/");
      const slot = parts[parts.length - 2];
      return json({
        login_id: slot,
        status: "pending",
        user_code: `${slot}-CODE`,
        verification_url: "https://auth.example.test/device",
      });
    }
    if (path.endsWith("/cancel")) return new Response(null, { status: 204 });
    return baseResponse(path);
  });
  render(
    <ConnectionsWorkspace
      {...props}
      view="models"
      onExternalLink={onExternalLink}
    />,
  );
  const blue = within(await screen.findByRole("group", { name: "blue Codex" }));
  const green = within(screen.getByRole("group", { name: "green Codex" }));
  fireEvent.click(blue.getByRole("button", { name: "Connect Codex" }));
  fireEvent.click(green.getByRole("button", { name: "Connect Codex" }));
  expect(await green.findByText("green-CODE")).toBeVisible();
  expect(await blue.findByText("blue-CODE")).toBeVisible();
  fireEvent.click(green.getByRole("link", { name: "Open OpenAI sign-in" }));
  expect(onExternalLink).toHaveBeenCalledWith(
    expect.anything(),
    "https://auth.example.test/device",
  );
  fireEvent.click(blue.getByRole("button", { name: "Cancel" }));
  await blue.findByRole("button", { name: "Connect Codex" });
  expect(green.getByText("green-CODE")).toBeVisible();
});

it("opens the matching Agent Keys editor panel from the agent's scoped detail", async () => {
  const props = workspaceProps((path) =>
    path === `${api}/egress`
      ? json({ agents: [keyAgent()] })
      : path === `${api}/egress/presets`
        ? json({ presets, validation, oauth_providers: [] })
        : baseResponse(path),
  );
  render(
    <RoutedWorkspace
      props={{
        ...props,
        view: "agents",
        agentName: "reader",
        identity: { ...identity, egress_enabled: true },
      }}
    />,
  );
  fireEvent.click(
    await screen.findByRole("button", { name: "Manage services" }),
  );
  expect(
    await screen.findByRole("button", { name: "Collapse Reader agent" }),
  ).toHaveAttribute("aria-expanded", "true");
  expect(screen.getByRole("button", { name: "Recent requests" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "Agent Keys" })).toHaveFocus();
});

// jsdom delivers viewport events but does not evaluate container queries.
function resizeWorkspace(pixels: number) {
  vi.stubGlobal("innerWidth", pixels);
  act(() => window.dispatchEvent(new Event("resize")));
}

it("keeps one scoped browser action on a directly opened detail across resizes", async () => {
  resizeWorkspace(500);
  const props = workspaceProps((path) =>
    path === `${api}/egress`
      ? json({ agents: [keyAgent()] })
      : path === `${api}/egress/presets`
        ? json({ presets, validation, oauth_providers: [] })
        : baseResponse(path),
  );
  const href =
    "https://gateway.example.test/connections/egress#egress-agent-reader";
  render(
    <ConnectionsWorkspace
      {...props}
      view="keys"
      agentName="reader"
      identity={{ ...identity, egress_enabled: true }}
      browserAction={<a href={href}>Open in browser</a>}
    />,
  );
  const name = "Collapse Reader agent";
  await screen.findByRole("button", { name });
  const expectScopedAction = () => {
    const link = screen.getByRole("link", { name: "Open in browser" });
    expect(link).toBeVisible();
    expect(link).toHaveAttribute("href", href);
    expect(screen.getByRole("button", { name })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
  };
  expectScopedAction();
  resizeWorkspace(1100);
  expectScopedAction();
  resizeWorkspace(500);
  expectScopedAction();
});

const groupedServices = ["notes", "files"].map(
  (provider): ConnectionService => ({
    provider,
    display_name: provider === "notes" ? "Notes" : "Files",
    account_scope: "user_agent",
    can_manage: true,
    is_shared: false,
    description: "",
    icon: null,
    tools: [provider],
    consent_group: { key: "docs", display_name: "Example docs" },
  }),
);
const groupedAgent = {
  ...agent,
  services: groupedServices,
  tools: groupedServices.map((service) => ({
    name: service.provider,
    display_name: service.display_name,
    provider: service.provider,
    description: "",
    icon: null,
    mcp_available: true,
  })),
};
const mixedScopeAgent = {
  ...groupedAgent,
  services: [
    groupedServices[0],
    {
      ...groupedServices[1],
      account_scope: "shared" as const,
      is_shared: true,
    },
  ],
};

const groupedState = (granted = false) =>
  json({
    connected: { notes: granted, files: false },
    egress_services: null,
  });

const groupReview = () =>
  json({ providers: { notes: "user_agent", files: "user_agent" } });

it.each(
  [
    ["grouped", "Check Example docs sign-in options for Reader agent"],
    ["individual", "Connect Files for Reader agent"],
    ["Agent Keys", "Connect GitHub for Agent Keys for GitHub"],
  ].flatMap(([flow, name]) =>
    ["modal", "banner"].map((surface) => [flow, surface, name]),
  ),
)(
  "returns keyboard focus after cancelling %s sign-in from the %s",
  async (flow, surface, name) => {
    const user = userEvent.setup();
    const external = vi.fn((event: MouseEvent<HTMLAnchorElement>) =>
      event.preventDefault(),
    );
    const keys = flow === "Agent Keys";
    const writes: string[] = [];
    let statusReads = 0;
    const props = workspaceProps((path, init) => {
      if (init.method !== "GET")
        writes.push(path.slice(path.lastIndexOf("/") + 1));
      if (path === api)
        return json({
          agents: [flow === "individual" ? mixedScopeAgent : groupedAgent],
        });
      if (path === `${api}/egress`)
        return json({
          agents: [
            keyAgent([
              credentialService({
                oauth: oauthStatus({
                  reuse_enabled: false,
                  reuse_access: null,
                }),
              }),
            ]),
          ],
        });
      if (path.endsWith("/state")) return groupedState();
      if (path.endsWith("/status")) {
        statusReads++;
        return json({
          connected: false,
          can_connect: true,
          reset_required: false,
        });
      }
      if (path.endsWith("/prepare")) return groupReview();
      if (path.endsWith("/oauth-reuse"))
        return new Response(null, { status: 204 });
      if (path.endsWith("/connect"))
        return json({
          provider: keys ? "github" : flow === "individual" ? "files" : "notes",
          auth_url: "https://auth.example.test/consent",
          completion_origin: "https://gateway.example.test",
          flow_id: "sample-flow",
          completion_secret: "sample-proof",
        });
      return baseResponse(path);
    });
    render(
      <ConnectionsWorkspace
        {...props}
        view={keys ? "keys" : "agents"}
        identity={{ ...identity, egress_enabled: keys }}
        onExternalLink={external}
      />,
    );
    fireEvent.click(
      await screen.findByRole("button", { name: "Expand Reader agent" }),
    );
    const opener = await screen.findByRole("button", { name });
    const neighborName = { name: "Connect Notes for Reader agent" };
    const neighbor =
      flow === "grouped" && (await screen.findByRole("button", neighborName));
    const initialStatusReads = statusReads;
    const press = async (button: HTMLElement) => {
      button.focus();
      await user.keyboard("{Enter}");
    };
    await press(opener);
    const review = within(await screen.findByRole("dialog"));
    expect(writes).toEqual(flow === "grouped" ? ["prepare"] : []);
    await press(review.getByRole("button", { name: "Continue" }));
    const consent = within(
      await screen.findByRole("dialog", { name: "Connect an account" }),
    );
    const link = await consent.findByRole("link", {
      name: "Continue in browser",
    });
    expect(link).toBeVisible();
    if (surface === "banner") {
      await press(link);
      await press(consent.getByRole("button", { name: "Hide for now" }));
      const resume = screen.getByRole("button", { name: "Resume sign-in" });
      await waitFor(() => expect(resume).toHaveFocus());
      expect(opener).toHaveAttribute("aria-disabled", "true");
      await press(opener);
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      resume.focus();
      await user.tab();
      expect(
        screen.getByRole("button", { name: "Cancel sign-in" }),
      ).toHaveFocus();
      await user.keyboard("{Enter}");
      expect(resume).not.toBeInTheDocument();
      expect(external).toHaveBeenCalledOnce();
    } else {
      await press(consent.getByRole("button", { name: "Cancel" }));
      expect(external).not.toHaveBeenCalled();
    }
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(writes).toEqual([
      ...(flow === "grouped" ? ["prepare"] : keys ? ["oauth-reuse"] : []),
      "connect",
    ]);
    await waitFor(
      () =>
        expect(
          document.activeElement?.getAttribute("aria-label"),
          "focus owner after cancelling sign-in",
        ).toBe(name),
      {
        onTimeout: (error) => error,
      },
    );
    if (flow === "grouped") {
      expect(statusReads, "pre-submit cancel must not refresh statuses").toBe(
        initialStatusReads,
      );
      await user.tab();
      expect(neighbor).toHaveFocus();
    }
  },
);

async function reviewGroup() {
  const opener = await screen.findByRole("button", {
    name: "Check Example docs sign-in options for Reader agent",
  });
  fireEvent.click(opener);
  const review = await screen.findByRole("dialog");
  expect(review).toHaveTextContent("Notes and Files for Reader agent");
  fireEvent.click(within(review).getByRole("button", { name: "Continue" }));
  return opener;
}

function mockReturnChannel() {
  const receiver = new EventTarget();
  const close = vi.fn();
  vi.stubGlobal(
    "BroadcastChannel",
    class {
      addEventListener = receiver.addEventListener.bind(receiver);
      close = close;
    },
  );
  return { receiver, close };
}

it("discards a late receipt when search removes the sign-in action, not when search matches it", async () => {
  const flowId = "example_files_123";
  const { receiver, close } = mockReturnChannel();
  const answer = vi.fn<Answer>((path, init) => {
    if (path === api) return json({ agents: [groupedAgent] });
    if (path.endsWith("/state")) return groupedState();
    if (path.endsWith("/status"))
      return json({
        connected: false,
        can_connect: true,
        reset_required: false,
        service_account: false,
      });
    if (path.endsWith("/files/connect"))
      return json({
        provider: "files",
        auth_url: "https://auth.example.test/consent",
        completion_origin: window.location.origin,
        flow_id: flowId,
        completion_secret: "sample-proof",
      });
    if (path === `${api}/oauth/complete` && init.method === "POST")
      return json({
        connected: ["files"],
        skipped: [],
        missing_capabilities: [],
      });
    return baseResponse(path);
  });
  render(<ConnectionsWorkspace {...workspaceProps(answer)} />);
  fireEvent.click(
    await screen.findByRole("button", { name: "Expand Reader agent" }),
  );
  fireEvent.click(
    await screen.findByRole("button", {
      name: "Connect Files for Reader agent",
    }),
  );
  fireEvent.click(
    await screen.findByRole("link", { name: "Continue in browser" }),
  );
  fireEvent.click(screen.getByRole("button", { name: "Hide for now" }));
  expect(screen.getAllByRole("button", { name: /^Cancel/ })).toEqual([
    screen.getByRole("button", { name: "Cancel sign-in" }),
  ]);

  const search = screen.getByRole("searchbox");
  await act(async () =>
    fireEvent.change(search, { target: { value: "Files" } }),
  );
  expect(screen.getByRole("button", { name: "Resume sign-in" })).toBeVisible();
  expect(close).not.toHaveBeenCalled();
  await act(async () =>
    fireEvent.change(search, { target: { value: "Notes" } }),
  );
  // The family check stays available without a hidden Files status row.
  expect(
    screen.getByRole("button", {
      name: "Check Example docs sign-in options for Reader agent",
    }),
  ).toBeEnabled();
  expect(
    screen.queryByRole("button", { name: "Connect Files for Reader agent" }),
  ).not.toBeInTheDocument();
  await act(async () =>
    receiver.dispatchEvent(
      new MessageEvent("message", {
        origin: window.location.origin,
        data: { flow_id: flowId, receipt: "r".repeat(43) },
      }),
    ),
  );
  expect(
    answer.mock.calls.some(([path]) => path === `${api}/oauth/complete`),
  ).toBe(false);
  expect(close).toHaveBeenCalledOnce();
  expect(
    screen.queryByRole("button", { name: "Resume sign-in" }),
  ).not.toBeInTheDocument();
});

it.each(["grouped", "individual", "same row"] as const)(
  "settles a hidden tool exchange for %s",
  async (flow) => {
    const flowId = "example_files_123";
    const { receiver } = mockReturnChannel();
    const grouped = flow === "grouped";
    const provider = grouped ? "notes" : "files";
    const warning =
      "Could not confirm whether the account connected. Check connection status before trying again.";
    let finish!: () => void;
    const deferred = new Promise<void>((resolve) => {
      finish = resolve;
    });
    const completePath = `${api}/oauth/complete`;
    const connectPath = `${api}/agents/reader/${grouped ? "consent-groups/docs" : "files"}/connect`;
    let saved = false;
    const answer = vi.fn<Answer>(async (path, init) => {
      if (path === api)
        return json({
          agents: [flow === "individual" ? mixedScopeAgent : groupedAgent],
        });
      if (path.endsWith("/state"))
        return json({
          connected: { [provider]: saved },
          egress_services: null,
        });
      if (path.endsWith("/status"))
        return json({
          connected: saved && path.endsWith(`/${provider}/status`),
          can_connect: true,
          reset_required: false,
          service_account: false,
        });
      if (path.endsWith("/prepare")) return groupReview();
      if (path === connectPath)
        return json({
          provider,
          auth_url: "https://auth.example.test/consent",
          completion_origin: window.location.origin,
          flow_id: flowId,
          completion_secret: "sample-proof",
        });
      if (path === completePath && init.method === "POST") {
        await deferred;
        saved = true;
        if (grouped)
          return json({
            connected: [provider],
            skipped: [{ provider: "files", reason: "Access not granted" }],
            missing_capabilities: [],
          });
        throw new Error(warning);
      }
      return baseResponse(path);
    });
    render(<ConnectionsWorkspace {...workspaceProps(answer)} />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Expand Reader agent" }),
    );
    const connect = {
      name: `Connect ${grouped ? "Notes" : "Files"} for Reader agent`,
    };
    const owner = grouped
      ? await reviewGroup()
      : await screen.findByRole("button", connect);
    if (!grouped) fireEvent.click(owner);
    if (flow === "individual")
      fireEvent.click(
        within(await screen.findByRole("dialog")).getByRole("button", {
          name: "Continue",
        }),
      );
    fireEvent.click(
      await screen.findByRole("link", { name: "Continue in browser" }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Hide for now" }));
    await act(async () => {
      const data = { flow_id: flowId, receipt: "r".repeat(43) };
      const origin = window.location.origin;
      receiver.dispatchEvent(new MessageEvent("message", { data, origin }));
      receiver.dispatchEvent(new MessageEvent("message", { data, origin }));
    });
    expect(screen.getByText(/Finishing sign-in/)).toBeVisible();
    if (grouped) {
      fireEvent.click(
        screen.getByRole("button", { name: "Collapse Reader agent" }),
      );
      fireEvent.click(
        screen.getByRole("button", { name: "Expand Reader agent" }),
      );
    } else if (flow === "individual") {
      fireEvent.click(screen.getByRole("radio", { name: "By service" }));
      fireEvent.click(screen.getByRole("button", { name: "Expand Files" }));
    }
    if (flow !== "same row") expect(owner).not.toBeInTheDocument();
    await screen.findByRole("button", connect);
    const posts = () =>
      answer.mock.calls
        .filter(([, init]) => init.method === "POST")
        .map(([path]) => path);
    const stateReads = () =>
      answer.mock.calls.filter(([path]) => path.endsWith("/state")).length;
    const priorReads = stateReads();
    expect(
      answer.mock.calls.find(([path]) => path === completePath)?.[1].signal
        ?.aborted,
      "submitted exchange must outlive the row",
    ).toBe(false);
    await act(async () => finish());
    expect(
      await screen.findByRole("button", {
        name: `Disconnect ${grouped ? "Notes" : "Files"} for Reader agent`,
      }),
    ).toBeVisible();
    expect(screen.queryByRole("button", connect)).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /^(Cancel|Resume) sign-in$/ }),
    ).not.toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", {
        name: grouped ? "Review results" : "Review sign-in issue",
      }),
    );
    const dialog = within(screen.getByRole("dialog"));
    if (grouped)
      expect(dialog.getByText("files: Access not granted")).toBeVisible();
    else expect(dialog.getByRole("alert")).toHaveTextContent(warning);
    expect(dialog.queryByRole("button", { name: "Try again" })).toBeNull();
    fireEvent.click(dialog.getByRole("button", { name: "Done" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(posts()).toEqual([
      ...(grouped ? [`${api}/agents/reader/consent-groups/docs/prepare`] : []),
      connectPath,
      completePath,
    ]);
    expect(stateReads()).toBe(priorReads + 1);
  },
);

it("ends a rejected grouped sign-in and leaves individual Connect actions available", async () => {
  const detail =
    "The services available for this sign-in do not match. Connect each service individually.";
  const start = vi.fn((_path: string) => json({ detail }, 409));
  render(
    <ConnectionsWorkspace
      {...workspaceProps((path, init) => {
        if (path === api) return json({ agents: [groupedAgent] });
        if (path.endsWith("/state")) return groupedState();
        if (path.endsWith("/status"))
          return json({
            connected: false,
            can_connect: true,
            reset_required: false,
          });
        if (path.endsWith("/prepare")) return groupReview();
        if (init.method === "POST") return start(path);
        return baseResponse(path);
      })}
    />,
  );
  fireEvent.click(
    await screen.findByRole("button", { name: "Expand Reader agent" }),
  );
  const group = { name: "Check Example docs sign-in options for Reader agent" };
  await reviewGroup();
  const dialog = within(await screen.findByRole("dialog"));
  expect(await dialog.findByRole("alert")).toHaveTextContent(detail);
  expect(
    dialog.queryByRole("link", { name: "Continue in browser" }),
  ).toBeNull();
  expect(dialog.queryByRole("button", { name: "Try again" })).toBeNull();
  fireEvent.click(dialog.getByRole("button", { name: "Done" }));
  expect(screen.getByRole("button", group)).toBeDisabled();
  expect(
    screen.getByRole("button", { name: "Connect Files for Reader agent" }),
  ).toBeEnabled();
  expect(start.mock.calls).toEqual([
    [`${api}/agents/reader/consent-groups/docs/connect`],
  ]);
});

it.each(["before", "after"] as const)(
  "completes the original grouped consent after resizing (refresh %s Done)",
  async (refreshWhen) => {
    const user = userEvent.setup();
    resizeWorkspace(1100);
    let releaseRefresh!: () => void;
    const refreshed = new Promise<void>((resolve) => {
      releaseRefresh = resolve;
    });
    let granted = false;
    let groupRequest: string | undefined;
    const props = workspaceProps(async (path, init) => {
      if (granted && refreshWhen === "after" && /\/(state|status)$/.test(path))
        await refreshed;
      if (path === api) return json({ agents: [groupedAgent] });
      if (path.endsWith("/state")) return groupedState(granted);
      if (path.endsWith("/status")) {
        const provider = path.includes("/notes/") ? "notes" : "files";
        return json({
          provider,
          connected: granted && provider === "notes",
          can_connect: true,
          reset_required: false,
          account_label: null,
          service_account: false,
        });
      }
      if (path.endsWith("/prepare")) return groupReview();
      if (path.endsWith("/consent-groups/docs/connect")) {
        groupRequest = init.body;
        return json({
          provider: "notes",
          auth_url: "https://auth.example.test/consent",
          completion_origin: "https://gateway.example.test",
          flow_id: "sample-flow",
          completion_secret: "sample-proof",
        });
      }
      if (path === `${api}/oauth/complete`) {
        expect(JSON.parse(init.body!)).toEqual({
          provider: "notes",
          flow_id: "sample-flow",
          completion_secret: "sample-proof",
          receipt: "sample-return",
        });
        granted = true;
        return json({
          connected: ["notes"],
          skipped: [{ provider: "files", reason: "Access not granted" }],
          missing_capabilities: [],
        });
      }
      return baseResponse(path);
    });
    render(
      <ConnectionsWorkspace
        {...props}
        onExternalLink={(event) => event.preventDefault()}
      />,
    );
    fireEvent.click(
      await screen.findByRole("button", { name: "Expand Reader agent" }),
    );
    const opener = await reviewGroup();
    const dialog = within(await screen.findByRole("dialog"));
    const input = await dialog.findByRole("textbox", { name: "Return code" });
    expect(JSON.parse(groupRequest!)).toEqual({
      expected_providers: ["notes", "files"],
      expected_account_scopes: { notes: "user_agent", files: "user_agent" },
    });
    const browser = dialog.getByRole("link", { name: "Continue in browser" });
    expect(browser).toHaveAttribute(
      "href",
      "https://auth.example.test/consent",
    );
    fireEvent.click(browser);
    fireEvent.change(input, { target: { value: "sample-return" } });
    input.focus();
    resizeWorkspace(500);
    expect(input).toHaveFocus();
    expect(screen.getByRole("textbox", { name: "Return code" })).toBe(input);
    fireEvent.click(dialog.getByRole("button", { name: "Hide for now" }));
    expect(screen.getAllByRole("button", { name: /^Cancel/ })).toEqual([
      screen.getByRole("button", { name: "Cancel sign-in" }),
    ]);
    resizeWorkspace(1100);
    fireEvent.click(screen.getByRole("button", { name: "Resume sign-in" }));
    const resumed = within(await screen.findByRole("dialog"));
    expect(resumed.getByRole("textbox", { name: "Return code" })).toHaveValue(
      "sample-return",
    );
    fireEvent.click(resumed.getByRole("button", { name: "Submit code" }));
    const result = await screen.findByRole("dialog", {
      name: "Connection results",
    });
    expect(within(result).getByText("files: Access not granted")).toBeVisible();
    if (refreshWhen === "before")
      await waitFor(() => expect(opener).not.toBeInTheDocument());
    else expect(opener).toBeInTheDocument();
    expect(result).toBeVisible();
    within(result).getByRole("button", { name: "Done" }).focus();
    await user.keyboard("{Enter}");
    expect(result).not.toBeInTheDocument();
    const heading = screen.getByRole("heading", { name: "Agents & tools" });
    let focusedBeforeRefresh = true;
    if (refreshWhen === "after") {
      await waitFor(() =>
        expect(document.activeElement).not.toBe(document.body),
      );
      focusedBeforeRefresh = document.activeElement === heading;
      await act(async () => releaseRefresh());
      await waitFor(() => expect(opener).not.toBeInTheDocument());
    }
    await waitFor(
      () =>
        expect(
          document.activeElement === heading,
          "focus returns to the workspace heading after Done",
        ).toBe(true),
      { onTimeout: (error) => error },
    );
    expect(focusedBeforeRefresh).toBe(true);
    expect(
      await screen.findByRole("button", {
        name: "Disconnect Notes for Reader agent",
      }),
    ).toBeVisible();
    expect(
      screen.getByRole("button", { name: "Connect Files for Reader agent" }),
    ).toBeVisible();
  },
);

it.each(["waiting", "submitting"] as const)(
  "collapses an Agent Keys row while its sign-in is %s",
  async (phase) => {
    const user = userEvent.setup();
    const flowId = "example_keys_1234";
    const { receiver, close } = mockReturnChannel();
    let finishExchange!: (value: Response) => void;
    const exchange = new Promise<Response>((resolve) => {
      finishExchange = resolve;
    });
    const complete = vi.fn(
      (_signal: AbortSignal | null | undefined) => exchange,
    );
    const props = workspaceProps((path, init) => {
      if (path === `${api}/egress`)
        return json({
          agents: [
            keyAgent([credentialService({ oauth: oauthStatus() })]),
            { ...keyAgent(), agent_name: "other_reader" },
          ],
        });
      if (path.endsWith("/connect"))
        return json({
          provider: "github",
          auth_url: "https://auth.example.test/consent",
          completion_origin: window.location.origin,
          flow_id: flowId,
          completion_secret: "sample-proof",
        });
      if (path === `${api}/oauth/complete`) return complete(init.signal);
      return baseResponse(path);
    });
    render(
      <ConnectionsWorkspace
        {...props}
        view="keys"
        identity={{ ...identity, egress_enabled: true }}
      />,
    );
    const expand = await screen.findAllByRole("button", {
      name: "Expand Reader agent",
    });
    expand.forEach((button) => fireEvent.click(button));
    const [owner, other] = screen.getAllByRole("button", {
      name: "Collapse Reader agent",
    });
    fireEvent.click(
      screen.getByRole("button", {
        name: "Connect GitHub for Agent Keys for GitHub",
      }),
    );
    fireEvent.click(
      await screen.findByRole("link", { name: "Continue in browser" }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Hide for now" }));
    fireEvent.click(other);
    const resume = () =>
      screen.queryByRole("button", { name: "Resume sign-in" });
    expect(resume()).toBeVisible();
    expect(close).not.toHaveBeenCalled();
    const receive = () =>
      act(async () =>
        receiver.dispatchEvent(
          new MessageEvent("message", {
            origin: window.location.origin,
            data: { flow_id: flowId, receipt: "r".repeat(43) },
          }),
        ),
      );
    if (phase === "submitting") {
      await receive();
      expect(
        screen.queryByRole("button", { name: "Cancel sign-in" }),
      ).not.toBeInTheDocument();
    }
    await user.click(owner);
    if (phase === "waiting") {
      await receive();
      expect(complete).not.toHaveBeenCalled();
    } else {
      expect(complete).toHaveBeenCalledOnce();
      expect(complete.mock.calls[0][0]?.aborted).toBe(false);
      expect(screen.getByText(/Finishing sign-in/)).toBeVisible();
      await act(async () =>
        finishExchange(
          json({
            connected: ["github"],
            skipped: [],
            missing_capabilities: [],
          }),
        ),
      );
    }
    expect(close).toHaveBeenCalledOnce();
    expect(owner).toHaveFocus();
    expect(resume()).not.toBeInTheDocument();
    expect(
      screen.queryByText(/Browser sign-in in progress/),
    ).not.toBeInTheDocument();
    fireEvent.click(owner);
    expect(
      screen.getByRole("button", {
        name: "Connect GitHub for Agent Keys for GitHub",
      }),
    ).toBeEnabled();
  },
);

it("does not write Agent Keys reuse when a hidden sign-in owns admission", async () => {
  const reuse = vi.fn(() => new Response(null, { status: 204 }));
  const start = vi.fn((_path: string) =>
    json({
      provider: "github",
      auth_url: "https://auth.example.test/consent",
      completion_origin: "https://gateway.example.test",
      flow_id: "sample-flow",
      completion_secret: "sample-proof",
    }),
  );
  const props = workspaceProps((path) => {
    if (path === `${api}/egress`)
      return json({
        agents: [
          keyAgent([
            credentialService({ oauth: oauthStatus() }),
            credentialService({
              name: "second",
              display_name: "Second service",
              oauth: oauthStatus({ reuse_enabled: false, reuse_access: null }),
            }),
          ]),
        ],
      });
    if (path === `${api}/egress/presets`)
      return json({ presets, validation, oauth_providers: [] });
    if (path.endsWith("/oauth-reuse")) return reuse();
    if (path.endsWith("/connect")) return start(path);
    return baseResponse(path);
  });
  render(
    <ConnectionsWorkspace
      {...props}
      view="keys"
      agentName="reader"
      identity={{ ...identity, egress_enabled: true }}
      onExternalLink={(event) => event.preventDefault()}
    />,
  );
  const click = async (name: string) =>
    fireEvent.click(await screen.findByRole("button", { name }));
  await click("Connect GitHub for Agent Keys for GitHub");
  fireEvent.click(
    await screen.findByRole("link", { name: "Continue in browser" }),
  );
  await click("Hide for now");
  await click("Connect GitHub for Agent Keys for Second service");
  await click("Continue");
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "already in progress",
  );
  expect(reuse).not.toHaveBeenCalled();
  expect(start).toHaveBeenCalledOnce();
  await click("Resume sign-in");
  expect(await screen.findByRole("dialog")).toHaveTextContent(
    "GitHub for Reader agent",
  );
});

it.each([
  {
    behavior: "retries browser sign-in without writing Agent Keys reuse again",
    reuseFails: false,
  },
  {
    behavior: "requires fresh consent after the Agent Keys allowance fails",
    reuseFails: true,
  },
  {
    behavior:
      "keeps a pending Agent Keys allowance write but skips sign-in after collapse",
    reuseFails: false,
    collapse: true,
  },
])("$behavior", async ({ reuseFails, collapse }) => {
  let finishAllowance!: (value: Response) => void;
  const allowance = new Promise<Response>((resolve) => {
    finishAllowance = resolve;
  });
  let writeSignal: AbortSignal | null | undefined;
  let reuseWrites = 0;
  let reuseAllowed = false;
  let starts = 0;
  const props = workspaceProps((path, init) => {
    if (path === `${api}/egress`)
      return json({
        agents: [
          keyAgent([
            credentialService({
              oauth: oauthStatus({
                reuse_enabled: reuseAllowed,
                reuse_access: reuseAllowed ? "read_write" : null,
              }),
            }),
          ]),
        ],
      });
    if (path === `${api}/egress/presets`)
      return json({ presets, validation, oauth_providers: [] });
    if (path.endsWith("/oauth-reuse")) {
      reuseWrites++;
      if (reuseFails && reuseWrites === 1)
        return json({ detail: "Could not allow Agent Keys." }, 409);
      reuseAllowed = true;
      if (collapse) {
        writeSignal = init.signal;
        return allowance;
      }
      return new Response(null, { status: 204 });
    }
    if (path.endsWith("/connect")) {
      starts++;
      if (!reuseFails && starts === 1)
        return json({ detail: "The browser session expired." }, 409);
      return json({
        provider: "github",
        auth_url: "https://auth.example.test/consent",
        completion_origin: "https://gateway.example.test",
        flow_id: "sample-flow",
        completion_secret: "sample-proof",
      });
    }
    return baseResponse(path);
  });
  render(
    <ConnectionsWorkspace
      {...props}
      view="keys"
      agentName="reader"
      identity={{ ...identity, egress_enabled: true }}
    />,
  );
  const openConsent = async () =>
    fireEvent.click(
      await screen.findByRole("button", {
        name: "Connect GitHub for Agent Keys for GitHub",
      }),
    );
  const confirmReuse = async () =>
    fireEvent.click(
      within(await screen.findByRole("dialog")).getByRole("button", {
        name: "Continue",
      }),
    );

  await openConsent();
  await confirmReuse();
  if (collapse) {
    fireEvent.click(
      await screen.findByRole("button", { name: "Collapse Reader agent" }),
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Expand Reader agent" }),
    );
    expect(writeSignal?.aborted).toBe(false);
    await act(async () => finishAllowance(new Response(null, { status: 204 })));
    expect(reuseWrites).toBe(1);
    expect(starts).toBe(0);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    return;
  }
  if (reuseFails) {
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not allow Agent Keys.",
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(starts).toBe(0);
    await openConsent();
    expect(reuseWrites).toBe(1);
    await confirmReuse();
  } else {
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
  }
  await screen.findByRole("link", { name: "Continue in browser" });
  expect(starts).toBe(reuseFails ? 1 : 2);
  expect(reuseWrites).toBe(reuseFails ? 2 : 1);
});

it.each([
  ["row link", "save"],
  ["editor", "save"],
  ["row link", "refresh"],
  ["editor", "refresh"],
  ["editor", "neither"],
] as const)(
  "scopes a separate-account prompt from the %s across %s",
  async (entry, collapseDuring) => {
    const gmail = credentialService({
      name: "google_gmail",
      display_name: "Gmail",
      oauth: oauthStatus({
        provider: "google_gmail",
        display_name: "Gmail",
        connected: true,
      }),
    });
    const extra = credentialService({
      name: "google_gmail-2",
      display_name: "Second Gmail",
      source: "user",
      separate_account: true,
      oauth: oauthStatus({
        provider: "google_gmail",
        display_name: "Gmail",
        reuse_enabled: false,
      }),
    });
    let finishSave!: (response: Response) => void;
    let finishListing!: (response: Response) => void;
    const save = new Promise<Response>((resolve) => {
      finishSave = resolve;
    });
    const listing = new Promise<Response>((resolve) => {
      finishListing = resolve;
    });
    const writes = vi.fn((_signal: AbortSignal | null | undefined) => save);
    const refresh = vi.fn(() => listing);
    let listed = false;
    const start = vi.fn(() =>
      json({
        provider: "google_gmail",
        auth_url: "https://auth.example.test/consent",
        completion_origin: window.location.origin,
        flow_id: "new-account",
        completion_secret: "sample-proof",
      }),
    );
    const props = workspaceProps((path, init) => {
      if (path === `${api}/egress`) {
        if (listed) return refresh();
        listed = true;
        return json({ agents: [keyAgent([gmail])] });
      }
      if (path === `${api}/egress/presets`)
        return json({
          presets,
          validation,
          oauth_providers: personal.providers,
        });
      if (
        init.method === "PUT" &&
        path === `${api}/egress/agents/reader/services/${extra.name}`
      )
        return writes(init.signal);
      if (init.method === "PUT" && path.endsWith(`/${extra.name}/oauth-reuse`))
        return new Response(null, { status: 204 });
      if (path.endsWith(`/${extra.name}/connect`)) return start();
      return baseResponse(path);
    });
    render(
      <ConnectionsWorkspace
        {...props}
        view="keys"
        agentName="reader"
        identity={{ ...identity, egress_enabled: true }}
      />,
    );
    const reopen = async () => {
      fireEvent.click(
        await screen.findByRole("button", { name: "Collapse Reader agent" }),
      );
      fireEvent.click(
        screen.getByRole("button", { name: "Expand Reader agent" }),
      );
    };
    if (entry === "row link") {
      fireEvent.click(
        await screen.findByRole("button", {
          name: "Add another Gmail account for Gmail",
        }),
      );
    } else {
      fireEvent.click(
        await screen.findByRole("button", {
          name: "Add service for Reader agent",
        }),
      );
      await presetsReady();
      fireEvent.change(screen.getByLabelText("Preset"), {
        target: { value: "google_gmail" },
      });
      fireEvent.click(screen.getByRole("button", { name: "Save and sign in" }));
    }
    await waitFor(() => expect(writes).toHaveBeenCalledOnce());
    if (collapseDuring === "save") {
      await reopen();
      expect(writes.mock.calls[0][0]?.aborted).toBe(false);
    }
    await act(async () => finishSave(new Response(null, { status: 204 })));
    expect(refresh).toHaveBeenCalledOnce();
    if (collapseDuring === "refresh") await reopen();
    await act(async () =>
      finishListing(json({ agents: [keyAgent([gmail, extra])] })),
    );
    if (collapseDuring !== "neither") {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      expect(start).not.toHaveBeenCalled();
      fireEvent.click(
        await screen.findByRole("button", {
          name: "Connect Gmail for Agent Keys for Second Gmail",
        }),
      );
    }
    const prompt = await screen.findByRole("dialog", {
      name: "Sign in to another Gmail account?",
    });
    fireEvent.click(within(prompt).getByRole("button", { name: "Continue" }));
    expect(
      await screen.findByRole("link", { name: "Continue in browser" }),
    ).toBeVisible();
    expect(writes).toHaveBeenCalledOnce();
    expect(start).toHaveBeenCalledOnce();
  },
);
