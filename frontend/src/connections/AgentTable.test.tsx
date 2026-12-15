import {
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { AgentTable } from "./AgentTable";
import { ConnectionsHostContext } from "./connectionsHost";
import type { AgentConnections, ConnectionStatus } from "./types";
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
const onAccountStatus = vi.fn();
const agents = [
  agent,
  {
    ...agent,
    agent_name: "pilot",
    agent_display_name: "Pilot",
    is_shared: false,
    services: [],
    tools: [],
  },
];
function renderTable(agentName?: string) {
  function Table() {
    const mcp = useMcpSelection();
    return (
      <AgentTable
        agents={agents}
        agentName={agentName}
        mcp={mcp}
        refreshVersion={0}
        onConnectionChange={vi.fn()}
        onAccountStatus={onAccountStatus}
      />
    );
  }
  render(
    <ConnectionsHostContext.Provider
      value={{
        request: async <T,>(path: string) =>
          (path.endsWith("/status") ? status : { enabled: false }) as T,
        connect: vi.fn(),
        embedded: {
          loadAvatar: async () => null,
          keysEnabled: false,
          navigate: vi.fn(),
        },
      }}
    >
      <Table />
    </ConnectionsHostContext.Provider>,
  );
}

afterEach(cleanup);

it("filters embedded agents by scope without dropping the current tool search", async () => {
  renderTable();
  const scope = within(
    screen.getByRole("radiogroup", { name: "Filter agents" }),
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
  expect(screen.getByRole("button", { name: "Expand Scribe" })).toBeVisible();
  expect(
    screen.queryByRole("button", { name: "Expand Pilot" }),
  ).not.toBeInTheDocument();
  fireEvent.click(shared);
  expect(shared).toBeChecked();
  await screen.findByText("Showing 1 of 2 agents");
});

it("shows the embedded account summary and preserves shared status and permissions on a deep link", async () => {
  renderTable("scribe");
  const summary = within(
    screen.getByRole("button", { name: "Collapse Scribe" }).closest("tr")!,
  );
  expect(summary.getByText("1/1 set")).toBeVisible();
  expect(summary.getByText("1 of 1 account set")).toBeInTheDocument();
  const tools = within(screen.getByRole("table", { name: "Scribe tools" }));
  expect(await tools.findByText("Connected", { exact: true })).toBeVisible();
  expect(tools.getByText("Team notebook")).toBeVisible();
  expect(tools.getByText("Shared with everyone using Scribe.")).toBeVisible();
  expect(
    tools.queryByRole("button", { name: /Connect|Disconnect/ }),
  ).not.toBeInTheDocument();
  expect(onAccountStatus).toHaveBeenCalledWith("scribe", "notes", status);
});
