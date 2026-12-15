import { Fragment, useEffect, useRef, useState } from "react";
import { Search } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { AgentTools, type AgentToolsProps } from "./AgentTools";
import { AgentIdentity } from "./AgentAvatar";
import {
  DirectoryDisclosure,
  IssueBadge,
  ServiceDirectory,
  agentSearchMatch,
  directoryLabel,
  serviceSearchMatches,
} from "./ConnectionDirectory";
import { keyCounts, keysSetText } from "./egressRowText";
import { ConnectionsLink } from "./ConnectionsLink";
import { useConnectionsHost } from "./connectionsHost";
import { McpAgentChoice } from "./ToolRow";
import { STACKED, STACKED_CELL, STACKED_LABEL } from "./stackedTable";
import type { AgentConnections, ConnectionService } from "./types";

const agentScopes = { all: "All", personal: "Personal", shared: "Shared" };
type Grouping = "agent" | "service";
const preferenceKey = (scope: string) =>
  `mindroom.connections.grouping:${scope}`;

function readGrouping(scope: string | undefined): Grouping {
  try {
    if (
      scope &&
      window.localStorage.getItem(preferenceKey(scope)) === "service"
    )
      return "service";
  } catch {
    // Storage can be unavailable in the embedded browser.
  }
  return "agent";
}

function AgentSummary({
  agent,
  compact,
}: {
  agent: AgentConnections;
  compact?: boolean;
}) {
  const keys = keyCounts(agent.egress_services ?? []);
  const set =
    keys.set +
    agent.services.filter((service) => service.connected === true).length;
  const total = agent.services.length + keys.total;
  const count = agent.tools.length;
  const tools = `${count} ${count === 1 ? "tool" : "tools"}`;
  // The agent's state fills in `egress_services` (null included) before anything is counted.
  const pending = agent.egress_services === undefined;
  const pendingLabel = agent.state_unavailable
    ? "Could not check accounts"
    : "Checking accounts…";
  const counted = Array.isArray(agent.egress_services)
    ? total === 1
      ? "account or key"
      : "accounts and keys"
    : total === 1
      ? "account"
      : "accounts";
  const summary = `${set} of ${total} ${counted} set`;
  if (compact)
    return (
      <>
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
                : "text-muted-foreground"
            }
          >
            <span aria-hidden="true">
              {set}/{total} set
            </span>
            <span className="sr-only">{summary}</span>
          </Badge>
        )}
      </>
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
}

function AgentDetails(props: AgentToolsProps) {
  const { agent } = props;
  const services = agent.egress_services;
  return (
    <section
      id={`agent-tools-${agent.agent_name}`}
      aria-labelledby={`agent-${agent.agent_name}`}
    >
      <AgentTools {...props} />
      {Array.isArray(services) && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-border/60 px-4 py-3">
          <h3 className="text-sm font-medium">API keys and accounts</h3>
          <span className="text-sm text-muted-foreground tabular-nums">
            {keysSetText(services)}
          </span>
          <ConnectionsLink
            view="keys"
            agentName={agent.agent_name}
            className="ms-auto min-h-8 content-center rounded text-xs font-medium text-primary underline-offset-4 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {services.length > 0 &&
            services.every((service) => !service.can_manage)
              ? "View services"
              : "Manage services"}
          </ConnectionsLink>
        </div>
      )}
    </section>
  );
}

type AgentTableProps = Omit<
  AgentToolsProps,
  "agent" | "agentLabel" | "byService" | "visibleProviders"
> & {
  agents: AgentConnections[];
  agentName?: string;
  preferenceScope?: string;
  hasIssue?: (agent: AgentConnections, service: ConnectionService) => boolean;
};

export function AgentTable({
  agents,
  agentName,
  preferenceScope,
  hasIssue = () => false,
  ...actions
}: AgentTableProps) {
  const { embedded } = useConnectionsHost();
  const { mcp } = actions;
  const [grouping, setGrouping] = useState<Grouping>(() =>
    embedded && !agentName ? readGrouping(preferenceScope) : "agent",
  );
  const updateGrouping = (next: string) => {
    if (next !== "agent" && next !== "service") return;
    setGrouping(next);
    try {
      if (preferenceScope)
        window.localStorage.setItem(preferenceKey(preferenceScope), next);
    } catch {
      // The explicit choice still applies to this visit.
    }
  };
  const [search, setSearch] = useState("");
  const [scope, setScope] = useState("all");
  const [expanded, setExpanded] = useState(
    () => new Set(agentName ? [agentName] : []),
  );
  const linkedRow = useRef<HTMLElement>(null);
  useEffect(() => {
    linkedRow.current?.scrollIntoView({ block: "nearest" });
  }, [agentName]);
  const toggle = (name: string) => {
    setExpanded((open) => {
      const next = new Set(open);
      if (!next.delete(name)) next.add(name);
      return next;
    });
  };
  const scoped = agents.filter((agent) =>
    scope === "personal"
      ? !agent.is_shared
      : scope === "shared"
        ? agent.is_shared
        : scope === "exposed"
          ? mcp.selectedTools(agent.agent_name) !== undefined
          : true,
  );
  const query = search.toLowerCase().trim();
  const matches = scoped.flatMap((agent) => {
    const match = agentSearchMatch(agent, query);
    return match ? [{ agent, hint: match.hint }] : [];
  });
  const agentLabels = agents.map((agent) => agent.agent_display_name);
  const agentLabel = (agent: AgentConnections) =>
    directoryLabel(agent.agent_display_name, agent.agent_name, agentLabels);
  const agentRow = (agent: AgentConnections, hint?: string) => {
    const open = expanded.has(agent.agent_name);
    const label = agentLabel(agent);
    return (
      <DirectoryDisclosure
        label={label}
        open={open}
        controls={`agent-tools-${agent.agent_name}`}
        describedBy={`agent-${agent.agent_name}-type`}
        onToggle={() => toggle(agent.agent_name)}
        compact={!embedded}
        summary={
          embedded && (
            <>
              {agent.services.some((service) => hasIssue(agent, service)) && (
                <IssueBadge />
              )}
              <AgentSummary agent={agent} compact />
              {!open && hint && (
                <span className="basis-full">Matches {hint}</span>
              )}
            </>
          )
        }
      >
        <AgentIdentity
          agent={agent}
          displayName={label}
          nameId={`agent-${agent.agent_name}`}
        />
      </DirectoryDisclosure>
    );
  };
  const empty =
    agents.length === 0
      ? "No agents are available on this server."
      : "No agents match your search.";
  const dir =
    globalThis.document?.documentElement.dir === "rtl" ? "rtl" : "ltr";
  const toggleStyle = "min-h-10 px-2.5 text-xs data-[state=on]:text-primary";
  return (
    <section
      className={
        embedded
          ? "@container min-w-0 space-y-3"
          : "@container overflow-hidden rounded-2xl border bg-card shadow-sm"
      }
      aria-label="Agent connections"
    >
      <div
        className={`flex flex-wrap items-center gap-2 ${embedded ? "" : "justify-between gap-3 border-b p-3 @xl:px-5"}`}
      >
        {!embedded && (
          <div className="flex items-center gap-2">
            <h2 className="font-semibold">Agents</h2>
            <span className="rounded-md bg-muted px-2 py-1 text-xs text-muted-foreground">
              {agents.length}
            </span>
          </div>
        )}
        <div
          className={`relative min-w-0 grow @xl:max-w-96 ${embedded ? "basis-52" : "basis-full @xl:ms-auto @xl:basis-0"}`}
        >
          <Search
            className="absolute start-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
          <Input
            type="search"
            aria-label="Search agents, tools, or services"
            placeholder="Search agents, tools, services"
            className="h-11 ps-9"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </div>
        {embedded ? (
          <div className="flex max-w-full flex-wrap gap-2">
            <ToggleGroup
              type="single"
              aria-label="Group connections by"
              dir={dir}
              value={grouping}
              onValueChange={updateGrouping}
              className="h-auto p-0.5"
            >
              <ToggleGroupItem value="agent" className={toggleStyle}>
                By agent
              </ToggleGroupItem>
              <ToggleGroupItem value="service" className={toggleStyle}>
                By service
              </ToggleGroupItem>
            </ToggleGroup>
            <ToggleGroup
              type="single"
              aria-label="Filter agents"
              dir={dir}
              value={scope}
              onValueChange={(next) => next && setScope(next)}
              className="h-auto p-0.5"
            >
              {Object.entries(agentScopes).map(([value, label]) => (
                <ToggleGroupItem
                  key={value}
                  value={value}
                  className={toggleStyle}
                >
                  {label}
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
          </div>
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
      {embedded && grouping === "service" ? (
        <ServiceDirectory
          agents={agents}
          scoped={scoped}
          query={query}
          agentLabel={agentLabel}
          hasIssue={hasIssue}
          {...actions}
        />
      ) : embedded ? (
        <>
          {matches.map(({ agent, hint }) => (
            <article
              key={agent.agent_name}
              ref={agent.agent_name === agentName ? linkedRow : undefined}
              className="rounded-xl border bg-card shadow-sm"
            >
              <h3>{agentRow(agent, hint)}</h3>
              {expanded.has(agent.agent_name) && (
                <AgentDetails
                  agent={agent}
                  agentLabel={agentLabel(agent)}
                  visibleProviders={
                    query
                      ? new Set(
                          agent.services
                            .filter((service) =>
                              serviceSearchMatches(agent, service, query),
                            )
                            .map((service) => service.provider),
                        )
                      : undefined
                  }
                  {...actions}
                />
              )}
            </article>
          ))}
          {!matches.length && (
            <p className="rounded-xl border bg-card p-8 text-center text-sm text-muted-foreground">
              {empty}
            </p>
          )}
        </>
      ) : (
        <div className="overflow-x-auto">
          <table
            aria-label="Agents"
            role="table"
            className={`w-full text-sm sm:min-w-[680px] ${STACKED.table}`}
          >
            <thead
              role="rowgroup"
              className={`bg-muted/30 text-xs text-muted-foreground ${STACKED.head}`}
            >
              <tr role="row">
                <th
                  scope="col"
                  className="w-[44%] py-3 ps-20 text-start font-medium @xl:ps-22"
                >
                  Agent
                </th>
                <th scope="col" className="px-3 py-3 font-medium @xl:px-5">
                  Tools & connections
                </th>
                <th scope="col" className="px-3 py-3 font-medium @xl:px-5">
                  MCP gateway
                </th>
              </tr>
            </thead>
            <tbody role="rowgroup" className={STACKED.body}>
              {matches.map(({ agent }) => (
                <Fragment key={agent.agent_name}>
                  <tr
                    role="row"
                    className={`border-t hover:bg-muted/30 ${STACKED.row} max-sm:py-2 ${expanded.has(agent.agent_name) ? "bg-muted/30" : ""}`}
                  >
                    <td
                      role="cell"
                      className={`px-3 py-3 @xl:px-5 ${STACKED_CELL} max-sm:py-1.5`}
                    >
                      {agentRow(agent)}
                    </td>
                    <td
                      role="cell"
                      data-label="Tools & connections"
                      className={`px-3 py-3 @xl:px-5 ${STACKED_CELL} ${STACKED_LABEL} max-sm:py-1.5`}
                    >
                      <AgentSummary agent={agent} />
                    </td>
                    <td
                      role="cell"
                      data-label="MCP gateway"
                      className={`px-3 py-3 @xl:px-5 ${STACKED_CELL} ${STACKED_LABEL} max-sm:py-1.5`}
                    >
                      <McpAgentChoice agent={agent} mcp={mcp} />
                    </td>
                  </tr>
                  {expanded.has(agent.agent_name) && (
                    <tr role="row" className={STACKED.row}>
                      <td
                        role="cell"
                        colSpan={3}
                        className={`border-t border-border/60 bg-background p-0 ${STACKED_CELL}`}
                      >
                        <AgentDetails
                          agent={agent}
                          agentLabel={agentLabel(agent)}
                          {...actions}
                        />
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
              {!matches.length && (
                <tr role="row" className={STACKED.row}>
                  <td
                    role="cell"
                    colSpan={3}
                    className={`px-5 py-12 text-center text-muted-foreground ${STACKED_CELL}`}
                  >
                    {empty}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
      {grouping === "agent" &&
        matches.length > 0 &&
        matches.length < agents.length && (
          <p
            className={`${embedded ? "px-1" : "border-t px-5 py-3"} text-xs text-muted-foreground tabular-nums`}
          >
            Showing {matches.length} of {agents.length} agents
          </p>
        )}
    </section>
  );
}
