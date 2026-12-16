import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { credentialService } from "@/test/egressServiceTestKit";
import { AgentsPanel, useAgentCatalog } from "./AgentsPanel";
import { ConnectionsHostContext } from "./connectionsHost";
import type {
  AgentConnections,
  ConnectionService,
  ConnectionStatus,
} from "./types";
import { useMcpSelection } from "./useMcpSelection";

const agent: AgentConnections = {
  agent_name: "scribe",
  agent_display_name: "Scribe",
  is_shared: true,
  can_use: true,
  managers: [],
  mcp_available: false,
  egress_services: null,
  services: [
    {
      provider: "notes",
      display_name: "Notes",
      description: "Keep notes",
      icon: null,
      connected: true,
      is_shared: true,
      can_manage: false,
      tools: ["notes"],
      consent_group: null,
    },
  ],
  tools: [
    {
      name: "notes",
      display_name: "Read notes",
      provider: "notes",
      description: "Find saved notes",
      icon: null,
      mcp_available: false,
    },
  ],
};
const status: ConnectionStatus = {
  provider: "notes",
  connected: true,
  can_connect: false,
  reset_required: false,
  account_label: "Team notebook",
  service_account: false,
};
const pilot: AgentConnections = {
  ...agent,
  agent_name: "pilot",
  agent_display_name: "Pilot",
  is_shared: false,
  services: [],
  tools: [],
};
const preferenceScope = JSON.stringify([
  "https://gateway.example.test",
  "@reader:example.test",
]);

function renderTable({
  agentName,
  scope = preferenceScope,
  agents = [agent, pilot],
  statuses = { "/scribe/notes": status },
  keysEnabled = false,
  gatewayEnabled = false,
}: {
  agentName?: string;
  scope?: string;
  agents?: AgentConnections[];
  statuses?: Record<string, ConnectionStatus>;
  keysEnabled?: boolean;
  gatewayEnabled?: boolean;
} = {}) {
  const paths: string[] = [];
  const starts: string[] = [];
  const mutations: object[] = [];
  const navigate = vi.fn();
  const connect = vi.fn(
    async (
      _provider: string | null,
      authorize: () => Promise<unknown>,
      _signal?: AbortSignal,
      _confirm?: (provider: string) => Promise<boolean>,
      _display?: { agentName: string; serviceName: string },
    ) => {
      await authorize();
    },
  );
  function Table() {
    const mcp = useMcpSelection();
    const catalog = useAgentCatalog();
    return (
      <AgentsPanel
        agentName={agentName}
        preferenceScope={scope}
        mcp={mcp}
        catalog={catalog}
      />
    );
  }
  return {
    paths,
    starts,
    mutations,
    connect,
    navigate,
    ...render(
      <ConnectionsHostContext.Provider
        value={{
          request: async <T,>(
            path: string,
            _signal: AbortSignal,
            method?: string,
            body?: object,
          ) => {
            paths.push(path);
            if (path === "/api/connections") return { agents } as T;
            if (path.endsWith("/state")) {
              const current = agents.find((item) =>
                path.endsWith(`/${item.agent_name}/state`),
              )!;
              return {
                egress_services: current.egress_services,
                connected: Object.fromEntries(
                  current.services.map(({ provider, connected }) => [
                    provider,
                    connected,
                  ]),
                ),
              } as T;
            }
            if (path.endsWith("/status")) {
              const key = path.slice(
                "/api/connections/agents".length,
                -"/status".length,
              );
              if (!statuses[key]) throw new Error("Unexpected status request");
              return statuses[key] as T;
            }
            if (path.endsWith("/office/prepare")) {
              const services = agents.find(
                (item) => item.agent_name === "pilot",
              )!.services;
              return {
                providers: Object.fromEntries(
                  services.map(({ provider, account_scope }) => [
                    provider,
                    account_scope,
                  ]),
                ),
              } as T;
            }
            if (path.endsWith("/connect")) starts.push(path);
            if (method === "POST") mutations.push({ path, body });
            return { enabled: gatewayEnabled, agents: {} } as T;
          },
          connect,
          authFlow: "return-code",
          loadAvatar: async () => null,
          navigation: { keysEnabled, navigate },
        }}
      >
        <Table />
      </ConnectionsHostContext.Provider>,
    ),
  };
}

const grouping = () =>
  within(screen.getByRole("radiogroup", { name: "Group connections by" }));
const byService = () => grouping().getByRole("radio", { name: "By service" });
const byAgent = () => grouping().getByRole("radio", { name: "By agent" });
const search = (value: string) =>
  fireEvent.change(screen.getByRole("searchbox"), { target: { value } });

const suite = { key: "office", display_name: "Office" };
const managedService = (
  provider: string,
  display_name: string,
): ConnectionService => ({
  ...agent.services[0],
  provider,
  display_name,
  tools: [provider],
  can_manage: true,
  is_shared: false,
  connected: false,
  consent_group: suite,
});
const office = {
  ...pilot,
  services: [
    {
      ...managedService("notes", "Notes"),
      account_scope: "user_agent" as const,
      tools: ["notes", "write_notes"],
    },
    {
      ...managedService("files", "Files"),
      account_scope: "user_agent" as const,
    },
  ],
  tools: [
    { ...agent.tools[0], display_name: "Notes" },
    {
      ...agent.tools[0],
      name: "write_notes",
      display_name: "Write notes",
      description: "Save a note to the notebook",
    },
    {
      ...agent.tools[0],
      name: "files",
      provider: "files",
      display_name: "Read files",
    },
  ],
};
const officeStatuses = {
  "/scribe/notes": status,
  "/pilot/notes": {
    ...status,
    connected: false,
    can_connect: true,
    account_label: null,
  },
  "/pilot/files": {
    ...status,
    provider: "files",
    connected: false,
    can_connect: true,
    account_label: null,
  },
};

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  localStorage.clear();
});

it("exposes tools directly while retaining one action per account in both table groupings", async () => {
  const configured = {
    ...office,
    mcp_available: true,
    tools: office.tools.map((tool) => ({ ...tool, mcp_available: true })),
  };
  const { mutations } = renderTable({
    agents: [configured],
    statuses: officeStatuses,
    gatewayEnabled: true,
  });
  fireEvent.click(await screen.findByRole("button", { name: "Expand Pilot" }));
  const write = await screen.findByRole("checkbox", {
    name: "Expose Write notes for Pilot through MCP",
  });
  expect(write).toBeVisible();
  const parent = screen.getByRole("table", { name: "Agents" });
  expect(
    within(parent).getByRole("columnheader", { name: "Agent" }),
  ).toBeVisible();
  const tools = screen.getByRole("table", { name: "Pilot tools" });
  expect(
    within(tools).getByRole("columnheader", { name: "Tool" }),
  ).toBeVisible();
  expect(within(tools).getByText("Save a note to the notebook")).toBeVisible();
  expect(
    await within(tools).findByRole("button", {
      name: "Connect Notes for Pilot",
    }),
  ).toBeVisible();
  fireEvent.click(write);
  await waitFor(() =>
    expect(mutations).toContainEqual({
      path: "/api/connections/mcp/selection",
      body: { agents: { pilot: ["write_notes"] } },
    }),
  );

  fireEvent.click(byService());
  fireEvent.click(screen.getByRole("button", { name: "Expand Notes" }));
  const service = screen.getByRole("table", { name: "Notes connections" });
  expect(
    within(service).getByRole("columnheader", { name: "Agent" }),
  ).toBeVisible();
  expect(
    within(service).getByRole("checkbox", {
      name: "Expose Write notes for Pilot through MCP",
    }),
  ).toBeVisible();
  expect(
    await within(service).findByRole("button", {
      name: "Connect Notes for Pilot",
    }),
  ).toBeVisible();
  expect(
    screen.queryByRole("checkbox", { name: "Expose Pilot through MCP" }),
  ).not.toBeInTheDocument();
});

it("filters embedded agents by scope without dropping the current tool search", async () => {
  renderTable();
  const scope = within(
    await screen.findByRole("radiogroup", { name: "Filter agents" }),
  );
  expect(scope.getByRole("radio", { name: "All" })).toBeChecked();
  const shared = scope.getByRole("radio", { name: "Shared" });
  fireEvent.change(screen.getByRole("searchbox"), {
    target: { value: "Read notes" },
  });
  fireEvent.click(scope.getByRole("radio", { name: "Personal" }));
  expect(screen.getByText("No agents match your search.")).toBeVisible();
  fireEvent.click(shared);
  expect(shared).toBeChecked();
  expect(screen.getByRole("searchbox")).toHaveValue("Read notes");
  const result = screen.getByRole("button", { name: "Expand Scribe" });
  expect(result).toBeVisible();
  expect(result).toHaveAccessibleDescription(
    expect.stringContaining("Matches Read notes"),
  );
  expect(
    screen.queryByRole("button", { name: "Expand Pilot" }),
  ).not.toBeInTheDocument();
  fireEvent.click(shared);
  expect(shared).toBeChecked();
  await screen.findByText("Showing 1 of 2 agents");
});

it("names MCP checkboxes for same-name agents by directory label without changing save IDs", async () => {
  const configured = {
    ...office,
    mcp_available: true,
    tools: [
      ...office.tools,
      {
        ...office.tools[0],
        name: "calculator",
        display_name: "Calculator",
        provider: null,
      },
    ].map((tool) => ({ ...tool, mcp_available: true })),
  };
  const { mutations } = renderTable({
    agents: [
      { ...agent, agent_display_name: "Pilot", mcp_available: true },
      configured,
    ],
    statuses: officeStatuses,
    gatewayEnabled: true,
  });
  fireEvent.click(
    await screen.findByRole("button", { name: "Expand Pilot (pilot)" }),
  );
  const [scribe, pilot] = screen.getAllByRole("checkbox", {
    name: /^Expose Pilot.* through MCP$/,
  });
  expect.soft(scribe).toHaveAccessibleName("Expose Pilot (scribe) through MCP");
  expect.soft(pilot).toHaveAccessibleName("Expose Pilot (pilot) through MCP");
  const linked = { name: /^Expose Write notes for Pilot.* through MCP$/ };
  expect
    .soft(screen.getByRole("checkbox", linked))
    .toHaveAccessibleName("Expose Write notes for Pilot (pilot) through MCP");
  fireEvent.click(
    screen.getByRole("button", { name: "Other tools for Pilot (pilot)" }),
  );
  expect
    .soft(
      screen.getByRole("checkbox", {
        name: /^Expose Calculator for Pilot.* through MCP$/,
      }),
    )
    .toHaveAccessibleName("Expose Calculator for Pilot (pilot) through MCP");

  fireEvent.click(byService());
  fireEvent.click(screen.getByRole("button", { name: "Expand Notes" }));
  const grant = screen.getByRole("checkbox", linked);
  expect
    .soft(grant)
    .toHaveAccessibleName("Expose Write notes for Pilot (pilot) through MCP");
  fireEvent.click(grant);
  await waitFor(() =>
    expect(mutations).toEqual([
      {
        path: "/api/connections/mcp/selection",
        body: { agents: { pilot: ["write_notes"] } },
      },
    ]),
  );
});

it("remembers explicit grouping per account and server, but not search or a linked agent's override", async () => {
  let page = renderTable();
  await screen.findByRole("searchbox");
  expect(byAgent()).toBeChecked();
  fireEvent.click(byService());
  search("Notes");
  fireEvent.click(byAgent());
  expect(screen.getByRole("searchbox")).toHaveValue("Notes");
  fireEvent.click(byService());
  page.unmount();

  page = renderTable({ agentName: "scribe" });
  const linked = await screen.findByRole("button", { name: "Collapse Scribe" });
  expect(byAgent()).toBeChecked();
  expect(linked).toHaveAccessibleDescription(
    expect.stringContaining("1 of 1 account set"),
  );
  expect(await screen.findByText("Team notebook")).toBeVisible();
  expect(screen.getByText("Shared with everyone using Scribe.")).toBeVisible();
  page.unmount();

  page = renderTable({
    scope: JSON.stringify([
      "https://other.example.test",
      "@reader:example.test",
    ]),
  });
  await screen.findByRole("searchbox");
  expect(byAgent()).toBeChecked();
  page.unmount();

  renderTable();
  await screen.findByRole("searchbox");
  expect(byService()).toBeChecked();
  expect(screen.getByRole("searchbox")).toHaveValue("");
});

it("lets people switch grouping when storage is blocked", async () => {
  vi.spyOn(window, "localStorage", "get").mockImplementation(() => {
    throw new DOMException("Blocked", "SecurityError");
  });
  renderTable();
  await screen.findByRole("searchbox");
  expect(byAgent()).toBeChecked();
  fireEvent.click(byService());
  expect(byService()).toBeChecked();
});

it("filters grants by service and toolkit without retargeting a managed action", async () => {
  const alternate = {
    ...agent,
    agent_name: "reviewer",
    services: [managedService("journal", "Notes")],
    tools: [{ ...agent.tools[0], provider: "journal" }],
  };
  const tasks = managedService("tasks", "Tasks");
  const { paths, starts, connect } = renderTable({
    agents: [
      {
        ...agent,
        services: [...agent.services, tasks],
        tools: [
          ...agent.tools,
          {
            ...agent.tools[0],
            name: "tasks",
            provider: "tasks",
            display_name: "List tasks",
          },
        ],
      },
      { ...office, agent_display_name: "Scribe" },
      alternate,
    ],
    statuses: {
      ...officeStatuses,
      "/scribe/tasks": { ...officeStatuses["/pilot/files"], provider: "tasks" },
    },
  });
  await screen.findByRole("searchbox");
  fireEvent.click(byService());
  expect(paths.filter((path) => path.endsWith("/status"))).toEqual([]);
  fireEvent.click(screen.getByRole("button", { name: "Expand Notes (notes)" }));
  expect(await screen.findByText("Team notebook")).toBeVisible();
  expect(
    screen.getByText("Only administrators can change this shared account."),
  ).toBeVisible();
  expect(
    screen.queryByRole("button", { name: /Disconnect/ }),
  ).not.toBeInTheDocument();
  search("Write notes");
  expect(screen.queryByText("Team notebook")).not.toBeInTheDocument();
  const action = await screen.findByRole("button", {
    name: "Connect Notes for Scribe (pilot)",
  });
  expect(byService()).toBeChecked();
  expect(
    screen.getByRole("button", {
      name: "Check Office sign-in options for Scribe (pilot)",
    }),
  ).toHaveTextContent("Check Office sign-in options for Scribe (pilot)");
  fireEvent.click(action);
  expect(starts).toEqual(["/api/connections/agents/pilot/notes/connect"]);
  expect(connect.mock.calls[0][4]).toEqual({
    agentName: "Scribe (pilot)",
    serviceName: "Notes",
    focusOwner: action,
    audience: "Only you can use this account, and only on Scribe (pilot).",
  });
  await waitFor(() => expect(action).toBeEnabled());

  fireEvent.click(byAgent());
  search("scribe");
  fireEvent.click(
    screen.getByRole("button", { name: "Expand Scribe (scribe)" }),
  );
  expect(
    await screen.findByRole("button", {
      name: "Connect Tasks for Scribe (scribe)",
    }),
  ).toBeEnabled();
  expect(screen.getByText("Personal account")).toBeVisible();
  expect(screen.getByText("Shared account")).toBeVisible();
  expect(
    screen.queryByRole("button", { name: /Disconnect/ }),
  ).not.toBeInTheDocument();
});

it("shows matching tools without sign-in alongside services in the selected scope", async () => {
  const calculator = {
    ...agent.tools[0],
    name: "calculator",
    display_name: "Calculate totals",
    description: "Do arithmetic",
    provider: null,
  };
  const { paths, starts, connect } = renderTable({
    agents: [
      {
        ...agent,
        tools: [
          { ...agent.tools[0], display_name: "Read calculator notes" },
          { ...calculator, display_name: "Shared calculator", description: "" },
        ],
      },
      {
        ...pilot,
        agent_display_name: agent.agent_display_name,
        tools: [
          calculator,
          { ...calculator, name: "clock", display_name: "Clock" },
        ],
      },
    ],
  });
  await screen.findByRole("searchbox");
  fireEvent.click(byService());
  expect(screen.queryByText("Calculate totals")).not.toBeInTheDocument();

  search("calculator");
  const services = within(
    screen.getByRole("heading", { name: "Services" }).parentElement!,
  );
  expect(services.getByText("1")).toBeVisible();
  const results = within(
    screen.getByRole("region", { name: "No sign-in needed" }),
  );
  expect(screen.getByRole("button", { name: "Expand Notes" })).toBeVisible();
  expect(results.getByText("Calculate totals").closest("li")).toHaveTextContent(
    "Scribe (pilot)",
  );
  expect(
    results.getByText("Shared calculator").closest("li"),
  ).toHaveTextContent("Scribe (scribe)");
  expect(results.getByText("Do arithmetic")).toBeVisible();
  expect(screen.queryByText("Clock")).not.toBeInTheDocument();

  const scope = within(
    screen.getByRole("radiogroup", { name: "Filter agents" }),
  );
  fireEvent.click(scope.getByRole("radio", { name: "Personal" }));
  expect(results.getByText("Calculate totals")).toBeVisible();
  expect(services.queryByText("0")).not.toBeInTheDocument();
  expect(screen.queryByText("Shared calculator")).not.toBeInTheDocument();
  expect(
    screen.queryByRole("button", { name: "Expand Notes" }),
  ).not.toBeInTheDocument();
  for (const query of ["Calculate totals", "pilot", "Scribe"]) {
    search(query);
    const matching = within(
      screen.getByRole("region", { name: "No sign-in needed" }),
    );
    expect(matching.getByText("Calculate totals")).toBeVisible();
    expect(matching.queryByText("Shared calculator")).not.toBeInTheDocument();
    if (query === "Calculate totals") {
      expect(matching.queryByText("Clock")).not.toBeInTheDocument();
    } else {
      expect(matching.getByText("Clock")).toBeVisible();
    }
    expect(matching.queryByRole("button")).not.toBeInTheDocument();
  }
  expect(byService()).toBeChecked();
  expect(paths.filter((path) => path.endsWith("/status"))).toEqual([]);
  expect(starts).toEqual([]);
  expect(connect).not.toHaveBeenCalled();
});

it.each([true, false])(
  "keeps Agent Keys matches in By service (navigation enabled: %s)",
  async (keysEnabled) => {
    const billing = credentialService({
      name: "billing_key",
      display_name: "Billing API",
      source: "user",
      rules: [{ host: "billing.example.test", port: null, path_prefix: "/" }],
    });
    const { navigate, paths, mutations } = renderTable({
      keysEnabled,
      agents: [
        { ...agent, egress_services: [billing] },
        { ...pilot, agent_display_name: "Scribe", egress_services: [billing] },
      ],
    });
    await screen.findByRole("searchbox");
    search("billing.example.test");
    expect(
      await screen.findByRole("button", { name: "Expand Scribe (pilot)" }),
    ).toHaveAccessibleDescription(
      expect.stringContaining("Matches Billing API"),
    );
    fireEvent.click(byService());
    expect(screen.getAllByText("Billing API")).toHaveLength(2);
    expect(screen.queryByText("0")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("radio", { name: "Personal" }));
    for (const query of ["billing.example.test", "Billing API", "pilot"]) {
      search(query);
      expect(screen.getByText("Billing API").closest("li")).toHaveTextContent(
        "Scribe (pilot)",
      );
    }
    const action = { name: "Billing API: Agent Keys for Scribe (pilot)" };
    if (keysEnabled) {
      fireEvent.click(screen.getByRole("button", action));
      expect(navigate).toHaveBeenCalledExactlyOnceWith("keys", "pilot");
    } else {
      expect(screen.queryByRole("button", action)).not.toBeInTheDocument();
    }
    search("");
    expect(screen.queryByText("Billing API")).not.toBeInTheDocument();
    expect(mutations).toEqual([]);
    expect(paths.filter((path) => path.endsWith("/status"))).toEqual([]);
  },
);

it("shows a zero connection count without opening the service", async () => {
  const { paths } = renderTable({ agents: [office], statuses: officeStatuses });
  await screen.findByRole("searchbox");
  fireEvent.click(byService());
  const row = screen.getByRole("button", { name: "Expand Notes" });
  await waitFor(() =>
    expect(row).toHaveAccessibleDescription("1 agent 0 of 1 connected"),
  );
  expect(paths.filter((path) => path.endsWith("/status"))).toEqual([]);
});

it("labels a server service account only after checking status", async () => {
  renderTable({
    agents: [{ ...office, services: [office.services[0]] }],
    statuses: {
      "/pilot/notes": {
        ...officeStatuses["/pilot/notes"],
        can_connect: false,
        service_account: true,
      },
    },
  });
  fireEvent.click(await screen.findByRole("button", { name: "Expand Pilot" }));
  expect(screen.getByText("Checking connection…")).toBeVisible();
  expect(screen.queryByText("Personal account")).not.toBeInTheDocument();
  expect(await screen.findByText("Server service account")).toBeVisible();
  expect(screen.queryByText("Personal account")).not.toBeInTheDocument();
  expect(
    screen.getByRole("button", { name: "Connect Notes for Pilot" }),
  ).toBeDisabled();
});

it.each(["agent", "service"])(
  "offers the same grouped sign-in before individual actions by %s",
  async (view) => {
    const { starts, connect } = renderTable({
      agents: [office],
      statuses: officeStatuses,
    });
    await screen.findByRole("searchbox");
    if (view === "service") fireEvent.click(byService());
    fireEvent.click(
      screen.getByRole("button", {
        name: view === "agent" ? "Expand Pilot" : "Expand Notes",
      }),
    );
    search("Write notes");
    const group = await screen.findByRole("button", {
      name: "Check Office sign-in options for Pilot",
    });
    const single = screen.getByRole("button", {
      name: "Connect Notes for Pilot",
    });
    expect(screen.getByText("Find saved notes")).toBeVisible();
    expect(screen.getByText("Write notes")).toBeVisible();
    expect(screen.getByText("Save a note to the notebook")).toBeVisible();
    expect(screen.getAllByText("Notes")).toHaveLength(1);
    expect(
      screen.queryByRole("button", { name: "Connect Files for Pilot" }),
    ).not.toBeInTheDocument();
    expect(
      group.compareDocumentPosition(single) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    fireEvent.click(group);
    const review = await screen.findByRole("dialog");
    expect(starts).toEqual([]);
    fireEvent.click(within(review).getByRole("button", { name: "Continue" }));
    expect(starts).toEqual([
      "/api/connections/agents/pilot/consent-groups/office/connect",
    ]);
    expect(connect.mock.calls[0][4]).toEqual({
      agentName: "Pilot",
      serviceName: "Notes and Files",
      focusOwner: group,
      audience: "Only you can use this account, and only on Pilot.",
    });
    await waitFor(() => expect(group).toBeEnabled());
  },
);

it("surfaces only verified issues after changing projection", async () => {
  renderTable({
    agents: [office],
    statuses: {
      ...officeStatuses,
      "/pilot/notes": {
        ...officeStatuses["/pilot/notes"],
        issue: "reauth_required",
        has_saved_grant: true,
      },
    },
  });
  await screen.findByRole("searchbox");
  expect(screen.queryByText("Needs attention")).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Expand Pilot" }));
  expect(await screen.findByText("Reconnect required")).toBeVisible();
  fireEvent.click(byService());
  expect(
    screen.getByRole("button", { name: "Expand Notes" }),
  ).toHaveAccessibleDescription(expect.stringContaining("Needs attention"));
  expect(screen.getAllByText("Needs attention")).toHaveLength(1);
});

it("reviews the real audience of each service in a group and sends exactly those expectations", async () => {
  const services = [
    { ...office.services[0], account_scope: "user" as const },
    {
      ...office.services[1],
      is_shared: true,
      account_scope: "unscoped" as const,
    },
  ];
  const { mutations, connect } = renderTable({
    agents: [{ ...office, is_shared: true, services }],
    statuses: officeStatuses,
  });
  fireEvent.click(await screen.findByRole("button", { name: "Expand Pilot" }));
  fireEvent.click(
    await screen.findByRole("button", { name: /Check Office sign-in options/ }),
  );
  const dialog = await screen.findByRole("dialog");
  expect(dialog).toHaveTextContent(
    /Notes: This is your personal connection across agents that use it/,
  );
  expect(dialog).toHaveTextContent(
    /Files: Anyone using an agent without a scope/,
  );
  expect(dialog).toHaveTextContent(
    "Agent Keys services you already allowed can use the account for commands without tool approvals.",
  );
  expect(
    dialog.textContent?.match(/If a shared worker can use this account/g),
  ).toHaveLength(1);
  expect(mutations).toEqual([]);
  fireEvent.click(within(dialog).getByRole("button", { name: "Continue" }));
  expect(mutations).toEqual([
    {
      path: "/api/connections/agents/pilot/consent-groups/office/connect",
      body: {
        expected_providers: ["notes", "files"],
        expected_account_scopes: { notes: "user", files: "unscoped" },
      },
    },
  ]);
  expect(connect.mock.calls[0][4]).toMatchObject({
    agentName: "Pilot",
    serviceName: "Notes and Files",
    audience: expect.stringContaining("Files:"),
  });
  expect(connect.mock.calls[0][4]).toHaveProperty(
    "audience",
    expect.stringContaining("If a shared worker can use this account"),
  );
});

it("does not combine a newly scoped status with an old row", async () => {
  const notes = { ...office.services[0], account_scope: "user" as const };
  const changed = {
    ...officeStatuses["/pilot/notes"],
    account_scope: "shared" as const,
    account_label: "Changed account",
  };
  renderTable({
    agents: [{ ...office, services: [notes, office.services[1]] }],
    statuses: {
      ...officeStatuses,
      "/pilot/notes": changed,
    },
  });
  fireEvent.click(await screen.findByRole("button", { name: "Expand Pilot" }));
  expect(
    await screen.findByText(/Reopen Connections and review/),
  ).toBeVisible();
  expect(screen.queryByText("Changed account")).not.toBeInTheDocument();
  expect(
    screen.queryByRole("button", { name: /^Connect Notes/ }),
  ).not.toBeInTheDocument();
});
