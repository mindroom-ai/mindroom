import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import {
  type ColumnDef,
  type ExpandedState,
  columnFilteringFeature,
  createExpandedRowModel,
  createFilteredRowModel,
  flexRender,
  globalFilteringFeature,
  rowExpandingFeature,
  tableFeatures,
  useTable,
} from "@tanstack/react-table";
import { ChevronDown, ChevronRight, Search } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { AgentTools } from "./AgentTools";
import { AgentIdentity } from "./AgentAvatar";
import { keyCounts, keysSetText } from "./egressRowText";
import { ConnectionsLink } from "./ConnectionsLink";
import { useConnectionsHost } from "./connectionsHost";
import { McpAgentChoice } from "./ToolRow";
import { STACKED, STACKED_CELL, STACKED_LABEL } from "./stackedTable";
import type { AgentConnections, ConnectionStatus } from "./types";
import type { McpSelectionState } from "./useMcpSelection";

type AgentTableRow = AgentConnections & { mcp: McpSelectionState };
const agentScopes = { all: "All", personal: "Personal", shared: "Shared" };

/**
 * How many of an agent's accounts and keys are set, out of all of them: its
 * connectable services plus its egress services, as its state says.
 */
function accountCounts(agent: AgentTableRow) {
  const keys = keyCounts(agent.egress_services ?? []);
  const connectedServices = agent.services.filter(
    (service) => service.connected === true,
  );
  return {
    set: keys.set + connectedServices.length,
    total: agent.services.length + keys.total,
  };
}

/** The agent's services and tools by name, for the search box. */
function searchTerms(agent: AgentConnections): string[] {
  return [
    agent.agent_name,
    agent.agent_display_name,
    ...agent.tools.flatMap((tool) => [tool.name, tool.display_name]),
    ...agent.services.flatMap((service) => [
      service.provider,
      service.display_name,
    ]),
    ...(agent.egress_services ?? []).flatMap((service) => [
      service.name,
      service.display_name,
      ...service.rules.map((rule) => rule.host),
    ]),
  ];
}

const features = tableFeatures({
  rowExpandingFeature,
  columnFilteringFeature,
  globalFilteringFeature,
  expandedRowModel: createExpandedRowModel(),
  filteredRowModel: createFilteredRowModel(),
});

const portalColumns: ColumnDef<typeof features, AgentTableRow>[] = [
  {
    id: "agent",
    header: "Agent",
    accessorFn: (agent) => agent.agent_display_name,
    cell: ({ row }) => {
      const agent = row.original;
      return (
        <button
          type="button"
          className="flex w-full items-center gap-2 rounded-md wrap-anywhere text-start focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          aria-label={`${row.getIsExpanded() ? "Collapse" : "Expand"} ${agent.agent_display_name}`}
          aria-describedby={`agent-${agent.agent_name}-type`}
          aria-expanded={row.getIsExpanded()}
          aria-controls={
            row.getIsExpanded() ? `agent-tools-${agent.agent_name}` : undefined
          }
          onClick={row.getToggleExpandedHandler()}
        >
          {row.getIsExpanded() ? (
            <ChevronDown
              className="h-4 w-4 shrink-0 text-muted-foreground"
              aria-hidden="true"
            />
          ) : (
            <ChevronRight
              className="h-4 w-4 shrink-0 text-muted-foreground rtl:rotate-180"
              aria-hidden="true"
            />
          )}
          <AgentIdentity
            agent={agent}
            displayName={agent.agent_display_name}
            nameId={`agent-${agent.agent_name}`}
          />
        </button>
      );
    },
  },
  {
    id: "tools",
    header: "Tools & connections",
    cell: function AgentSummary({ row }) {
      const { embedded } = useConnectionsHost();
      const { set, total } = accountCounts(row.original);
      const count = row.original.tools.length;
      const tools = `${count} ${count === 1 ? "tool" : "tools"}`;
      // The agent's state fills in `egress_services`, null included, so nothing is counted before it arrives.
      const pending = row.original.egress_services === undefined;
      const pendingLabel = row.original.state_unavailable
        ? "Could not check accounts"
        : "Checking accounts…";
      // An agent that shows no keys, as while Agent Keys is off, counts only accounts.
      const counted = Array.isArray(row.original.egress_services)
        ? total === 1
          ? "account or key"
          : "accounts and keys"
        : total === 1
          ? "account"
          : "accounts";
      const summary = `${set} of ${total} ${counted} set`;
      if (embedded)
        return (
          <div className="flex flex-wrap items-center justify-end gap-x-3 gap-y-1.5 text-xs text-muted-foreground tabular-nums @max-xs:justify-start">
            <span>{tools}</span>
            {pending || total === 0 ? (
              <span>{pending ? pendingLabel : "No setup needed"}</span>
            ) : (
              <Badge
                variant="secondary"
                title={summary}
                className={
                  set === total
                    ? "bg-emerald-500/12 text-emerald-800 dark:text-emerald-300"
                    : set > 0
                      ? "bg-primary/10 text-primary"
                      : "text-muted-foreground"
                }
              >
                <span aria-hidden="true">
                  {set}/{total} set
                </span>
                <span className="sr-only">{summary}</span>
              </Badge>
            )}
          </div>
        );
      return (
        <span className="text-muted-foreground tabular-nums">
          {pending
            ? `${tools} / ${pendingLabel}`
            : total === 0
              ? tools
              : `${tools} / ${summary}`}
        </span>
      );
    },
  },
  {
    id: "mcp",
    header: "MCP gateway",
    cell: ({ row }) => {
      return <McpAgentChoice agent={row.original} mcp={row.original.mcp} />;
    },
  },
];

const embeddedColumns = portalColumns.filter((column) => column.id !== "mcp");

/**
 * How many of an agent's API keys and accounts are set, when the viewer may
 * use its egress credentials, with a link to where they are set: the Agent
 * Keys page, the one place that manages them.
 */
function AgentEgress({ agent }: { agent: AgentConnections }) {
  const services = agent.egress_services;
  // An array, even an empty one, marks an agent that can use egress credentials; nothing shows until its state loads.
  if (!Array.isArray(services)) return null;
  // Nobody who can change none of an agent's services manages it; with no services there is no telling.
  const viewOnly =
    services.length > 0 && services.every((service) => !service.can_manage);
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-border/60 px-5 py-3">
      <h3 className="text-sm font-medium">API keys and accounts</h3>
      <span className="text-sm text-muted-foreground tabular-nums">
        {keysSetText(services)}
      </span>
      <ConnectionsLink
        view="keys"
        agentName={agent.agent_name}
        className="ms-auto min-h-8 content-center rounded text-xs font-medium text-primary underline-offset-4 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        {viewOnly ? "View services" : "Manage services"}
      </ConnectionsLink>
    </div>
  );
}

export function AgentTable({
  agents,
  agentName,
  mcp,
  refreshVersion,
  onConnectionChange,
  onAccountStatus,
}: {
  agents: AgentConnections[];
  agentName?: string;
  mcp: McpSelectionState;
  refreshVersion: number;
  onConnectionChange: () => void;
  /** Told each time one of an agent's account statuses loads. */
  onAccountStatus: (
    agentName: string,
    provider: string,
    status: ConnectionStatus,
  ) => void;
}) {
  const { embedded } = useConnectionsHost();
  const columns = embedded ? embeddedColumns : portalColumns;
  const stacked = embedded
    ? {
        table: "@max-xs:block",
        head: "@max-lg:sr-only",
        body: "@max-xs:block",
        row: "@max-xs:block",
      }
    : STACKED;
  const cellStyle = embedded
    ? "@max-xs:block @max-xs:py-1.5"
    : `${STACKED_CELL} max-sm:py-1.5`;
  const [expanded, setExpanded] = useState<ExpandedState>(() =>
    agentName ? { [`connection:${agentName}`]: true } : {},
  );
  const [search, setSearch] = useState("");
  const [scope, setScope] = useState("all");
  const linkedRow = useRef<HTMLTableRowElement>(null);
  useEffect(() => {
    linkedRow.current?.scrollIntoView({ block: "nearest" });
  }, [agentName]);
  const data = useMemo(
    () =>
      agents
        .filter((agent) =>
          scope === "personal"
            ? !agent.is_shared
            : scope === "shared"
              ? agent.is_shared
              : scope === "exposed"
                ? mcp.selectedTools(agent.agent_name) !== undefined
                : true,
        )
        .map((agent) => ({ ...agent, mcp })),
    [agents, scope, mcp],
  );
  const table = useTable({
    features,
    data,
    columns,
    state: { expanded, globalFilter: search },
    onExpandedChange: setExpanded,
    onGlobalFilterChange: setSearch,
    getRowId: (agent) => `connection:${agent.agent_name}`,
    getRowCanExpand: () => true,
    // Each agent's state arrives as new data; an opened agent stays open, since rows keep their ids.
    autoResetExpanded: false,
    globalFilterFn: (row, _column, value: string) => {
      const needle = value.toLowerCase().trim();
      return searchTerms(row.original).some((name) =>
        name.toLowerCase().includes(needle),
      );
    },
  });
  return (
    <section
      className="@container overflow-hidden rounded-2xl border bg-card shadow-sm"
      aria-label="Agent connections"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b p-3 @xl:px-5">
        <div className="flex items-center gap-2">
          {!embedded && <h2 className="font-semibold">Agents</h2>}
          <span className="rounded-md bg-muted px-2 py-1 text-xs text-muted-foreground">
            {agents.length}
            {embedded && (agents.length === 1 ? " agent" : " agents")}
          </span>
        </div>
        <div className="flex min-w-0 grow basis-full flex-wrap items-center gap-2 @xl:grow-0 @xl:basis-auto">
          <div className="relative min-w-0 grow basis-52 @xl:w-64">
            <Search
              className="absolute start-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
              aria-hidden="true"
            />
            <Input
              type="search"
              aria-label="Search agents, tools, or services"
              placeholder="Agents, tools, services"
              className="h-11 ps-9"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
          </div>
          {embedded ? (
            <ToggleGroup
              type="single"
              aria-label="Filter agents"
              dir={
                globalThis.document?.documentElement.dir === "rtl"
                  ? "rtl"
                  : "ltr"
              }
              value={scope}
              onValueChange={(next) => {
                if (next) setScope(next);
              }}
              className="h-auto min-w-0 max-w-full gap-0.5"
            >
              {Object.entries(agentScopes).map(([value, label]) => (
                <ToggleGroupItem
                  key={value}
                  value={value}
                  className="min-h-9 min-w-0 wrap-anywhere whitespace-normal px-2.5 text-xs data-[state=on]:bg-primary/12 data-[state=on]:text-primary @max-xl:min-h-11"
                >
                  {label}
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
          ) : (
            <select
              aria-label="Filter agents"
              value={scope}
              onChange={(event) => setScope(event.target.value)}
              className="glass-control h-11 max-w-full rounded-lg px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <option value="all">All agents</option>
              <option value="personal">Personal</option>
              <option value="shared">Shared</option>
              {mcp.selection?.enabled && (
                <option value="exposed">On MCP gateway</option>
              )}
            </select>
          )}
        </div>
      </div>
      <div className={embedded ? "min-w-0" : "overflow-x-auto"}>
        <table
          aria-label="Agents"
          role="table"
          className={`w-full text-sm ${embedded ? "table-fixed" : "sm:min-w-[680px]"} ${stacked.table}`}
        >
          <thead
            role="rowgroup"
            className={`bg-muted/30 text-start text-xs text-muted-foreground ${stacked.head}`}
          >
            {table.getHeaderGroups().map((group) => (
              <tr key={group.id} role="row">
                {group.headers.map((header) => (
                  <th
                    key={header.id}
                    scope="col"
                    role="columnheader"
                    // Keep the column width aligned with Tool below, and the heading with agent names.
                    className={`px-3 py-3 font-medium @xl:px-5 ${header.column.id === "agent" ? "w-[44%] ps-20 text-start @xl:ps-22" : embedded ? "text-end" : ""}`}
                  >
                    {flexRender(
                      header.column.columnDef.header,
                      header.getContext(),
                    )}
                  </th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody role="rowgroup" className={stacked.body}>
            {table.getRowModel().rows.map((row) => (
              <Fragment key={row.id}>
                <tr
                  ref={
                    row.original.agent_name === agentName
                      ? linkedRow
                      : undefined
                  }
                  role="row"
                  className={`border-t transition-colors hover:bg-muted/30 ${stacked.row} ${embedded ? "@max-xs:py-2" : "max-sm:py-2"} ${row.getIsExpanded() ? "bg-muted/30" : ""}`}
                >
                  {row.getAllCells().map((cell) => (
                    <td
                      key={cell.id}
                      role="cell"
                      data-label={
                        embedded || cell.column.id === "agent"
                          ? undefined
                          : String(cell.column.columnDef.header)
                      }
                      className={`px-3 py-3 @xl:px-5 ${cellStyle} ${embedded || cell.column.id === "agent" ? "" : STACKED_LABEL}`}
                    >
                      {flexRender(
                        cell.column.columnDef.cell,
                        cell.getContext(),
                      )}
                    </td>
                  ))}
                </tr>
                {row.getIsExpanded() && (
                  <tr role="row" className={stacked.row}>
                    <td
                      role="cell"
                      colSpan={columns.length}
                      className={`border-t border-border/60 p-0 ${embedded ? "@max-xs:block" : STACKED_CELL}`}
                    >
                      <section
                        id={`agent-tools-${row.original.agent_name}`}
                        aria-labelledby={`agent-${row.original.agent_name}`}
                        className="bg-background"
                      >
                        <AgentTools
                          agent={row.original}
                          mcp={mcp}
                          refreshVersion={refreshVersion}
                          onConnectionChange={onConnectionChange}
                          onAccountStatus={onAccountStatus}
                        />
                        <AgentEgress agent={row.original} />
                      </section>
                    </td>
                  </tr>
                )}
              </Fragment>
            ))}
            {!table.getRowModel().rows.length && (
              <tr role="row" className={stacked.row}>
                <td
                  role="cell"
                  colSpan={columns.length}
                  className={`px-5 py-12 text-center text-muted-foreground ${embedded ? "@max-xs:block" : STACKED_CELL}`}
                >
                  {agents.length === 0
                    ? "No agents are available on this server."
                    : "No agents match your search."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {/* Only a search or filter leaves agents out, so only then is there a count to give. */}
      {table.getRowModel().rows.length > 0 &&
        table.getRowModel().rows.length < agents.length && (
          <p className="border-t px-5 py-3 text-xs text-muted-foreground tabular-nums">
            Showing {table.getRowModel().rows.length} of {agents.length} agents
          </p>
        )}
    </section>
  );
}
