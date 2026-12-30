import { Fragment, useEffect, useRef, useState } from "react";
import { Search } from "lucide-react";
import { Input } from "@/components/ui/input";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { AgentTools, type AgentToolsProps } from "./AgentTools";
import { AgentAvatar } from "./AgentAvatar";
import { EncryptedRooms } from "./EncryptedRooms";
import {
  DirectoryDisclosure,
  IssueBadge,
  ServiceDirectory,
  agentSearchMatch,
  directoryLabel,
  serviceDirectoryResults,
} from "./ConnectionDirectory";
import {
  DirectoryCell,
  DirectoryInset,
  DirectoryTable,
  agentToolsHeading,
  gatewayHeading,
} from "./DirectoryTable";
import { keyCounts, keysSetText } from "./egressRowText";
import { ConnectionsLink } from "./ConnectionsLink";
import { McpAgentChoice } from "./ToolRow";
import { useConnectionsHost } from "./connectionsHost";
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
    // Storage can be unavailable in the browser.
  }
  return "agent";
}

function AgentSummary({ agent }: { agent: AgentConnections }) {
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
  const summary =
    total === 0
      ? "No accounts or keys listed"
      : `${set} of ${total} ${counted} set`;
  return (
    <>
      <bdi>{tools}</bdi>
      <bdi>{pending ? pendingLabel : summary}</bdi>
    </>
  );
}

function AgentDetails(props: AgentToolsProps) {
  const { agent } = props;
  const services = agent.egress_services;
  const { navigation, agentDevice } = useConnectionsHost();
  return (
    <section
      id={`agent-tools-${agent.agent_name}`}
      aria-labelledby={`agent-${agent.agent_name}`}
    >
      <AgentTools {...props} />
      {agentDevice &&
        !agent.is_shared &&
        agent.tools.some(({ name }) => name === "matrix_user") && (
          <EncryptedRooms
            agent={agent.agent_name}
            name={props.agentLabel}
            host={agentDevice}
          />
        )}
      {Array.isArray(services) && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-border/60 px-4 py-3">
          <h3 className="text-sm font-medium">API keys and accounts</h3>
          <span className="text-sm text-muted-foreground tabular-nums">
            {keysSetText(services)}
          </span>
          {navigation?.keysEnabled && (
            <ConnectionsLink
              view="keys"
              agentName={agent.agent_name}
              className="ms-auto min-h-11 content-center rounded-lg px-2 text-sm font-medium text-primary underline-offset-4 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring @md:pointer-fine:min-h-9"
            >
              {services.length > 0 &&
              services.every((service) => !service.can_manage)
                ? "View services"
                : "Manage services"}
            </ConnectionsLink>
          )}
        </div>
      )}
    </section>
  );
}

type AgentTableProps = Omit<
  AgentToolsProps,
  "agent" | "agentLabel" | "query"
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
  const { mcp } = actions;
  const gateway = mcp.selection?.enabled === true;
  const [grouping, setGrouping] = useState<Grouping>(() =>
    !agentName ? readGrouping(preferenceScope) : "agent",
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
  const effectiveScope = !gateway && scope === "exposed" ? "all" : scope;
  const [expanded, setExpanded] = useState(
    () => new Set(agentName ? [agentName] : []),
  );
  const linkedRow = useRef<HTMLTableRowElement>(null);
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
    effectiveScope === "personal"
      ? !agent.is_shared
      : effectiveScope === "shared"
        ? agent.is_shared
        : effectiveScope === "exposed"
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
  const services =
    grouping === "service"
      ? serviceDirectoryResults(agents, scoped, query)
      : undefined;
  const resultCount = services ? services.results.length : matches.length;
  const headings = [
    "Agent",
    agentToolsHeading,
    ...(gateway ? [gatewayHeading] : []),
  ];
  const agentRow = (agent: AgentConnections, hint?: string) => {
    const open = expanded.has(agent.agent_name);
    const label = agentLabel(agent);
    const nameId = `agent-${agent.agent_name}`;
    const summaryId = `${nameId}-summary`;
    return (
      <Fragment key={agent.agent_name}>
        <tr
          role="row"
          data-open={open}
          ref={agent.agent_name === agentName ? linkedRow : undefined}
        >
          <th role="rowheader" scope="row">
            <DirectoryDisclosure
              label={label}
              open={open}
              controls={`agent-tools-${agent.agent_name}`}
              nameId={nameId}
              summaryId={summaryId}
              icon={
                <AgentAvatar
                  agent={agent}
                  className="size-10 rounded-[10px] outline-none"
                />
              }
              caption={agent.is_shared ? "Shared" : "Personal"}
              onToggle={() => toggle(agent.agent_name)}
            />
          </th>
          <DirectoryCell label={agentToolsHeading} id={summaryId}>
            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-xs text-muted-foreground tabular-nums">
              <AgentSummary agent={agent} />
              {agent.services.some((service) => hasIssue(agent, service)) && (
                <IssueBadge />
              )}
              {!agent.can_use && <span>Credential management only</span>}
              {!open && hint && (
                <span className="basis-full">Matches {hint}</span>
              )}
            </div>
          </DirectoryCell>
          {gateway && (
            <DirectoryCell label={gatewayHeading}>
              {agent.can_use &&
                (agent.mcp_available ? (
                  <McpAgentChoice agent={agent} agentLabel={label} mcp={mcp} />
                ) : (
                  <span className="text-xs text-muted-foreground">
                    MindRoom only
                  </span>
                ))}
            </DirectoryCell>
          )}
        </tr>
        {open && (
          <DirectoryInset columns={headings.length}>
            <AgentDetails
              agent={agent}
              agentLabel={label}
              query={query}
              {...actions}
            />
          </DirectoryInset>
        )}
      </Fragment>
    );
  };
  const empty =
    agents.length === 0
      ? "No agents are available on this server."
      : "No agents match your search.";
  const dir =
    globalThis.document?.documentElement.dir === "rtl" ? "rtl" : "ltr";
  const segments =
    "h-auto max-w-full flex-wrap items-stretch gap-0.5 rounded-lg p-0.5 ring-1 ring-border ring-inset";
  const segment =
    "min-h-8 min-w-8 flex-auto rounded-md px-2 text-center text-xs whitespace-normal data-[state=on]:shadow-none pointer-coarse:min-h-11";
  return (
    <section
      className="connections-directory @container min-w-0 overflow-clip rounded-xl border bg-card shadow-sm"
      aria-label="Agent connections"
      data-gateway={gateway}
    >
      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-2 px-3 py-2.5 @md:px-4">
        <div className="me-auto flex items-center gap-2">
          <h2 className="text-sm font-semibold">
            {services ? "Services" : "Agents"}
          </h2>
          {(!services || resultCount > 0) && (
            <span className="rounded-md border bg-muted/40 px-1.5 py-0.5 text-xs text-muted-foreground tabular-nums">
              {resultCount}
            </span>
          )}
        </div>
        <ToggleGroup
          type="single"
          aria-label="Group connections by"
          dir={dir}
          value={grouping}
          onValueChange={updateGrouping}
          className={segments}
        >
          <ToggleGroupItem value="agent" className={segment}>
            By agent
          </ToggleGroupItem>
          <ToggleGroupItem value="service" className={segment}>
            By service
          </ToggleGroupItem>
        </ToggleGroup>
        <div className="relative min-w-0 grow basis-44 @2xl:max-w-xs">
          <Search
            className="absolute start-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
          <Input
            type="search"
            aria-label="Search agents, tools, or services"
            placeholder="Search…"
            className="connections-search h-9 ps-9 text-xs pointer-coarse:h-11"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </div>
        <ToggleGroup
          type="single"
          aria-label="Filter agents"
          dir={dir}
          value={effectiveScope}
          onValueChange={(next) => next && setScope(next)}
          className={`${segments} grow @lg:grow-0`}
        >
          {Object.entries(agentScopes).map(([value, label]) => (
            <ToggleGroupItem key={value} value={value} className={segment}>
              {label}
            </ToggleGroupItem>
          ))}
          {gateway && (
            <ToggleGroupItem
              value="exposed"
              aria-label="On MCP gateway"
              className={segment}
            >
              <span>
                On MCP
                <span className="hidden @min-[19rem]/connections-directory:inline">
                  {" gateway"}
                </span>
              </span>
            </ToggleGroupItem>
          )}
        </ToggleGroup>
      </div>
      {services ? (
        <ServiceDirectory
          directory={services}
          scoped={scoped}
          query={query}
          agentLabel={agentLabel}
          hasIssue={hasIssue}
          {...actions}
        />
      ) : (
        <DirectoryTable primary label="Agents" headings={headings}>
          {matches.map(({ agent, hint }) => agentRow(agent, hint))}
          {!matches.length && (
            <DirectoryInset columns={headings.length}>
              <p className="px-4 py-8 text-center text-sm text-muted-foreground">
                {empty}
              </p>
            </DirectoryInset>
          )}
        </DirectoryTable>
      )}
      {grouping === "agent" &&
        matches.length > 0 &&
        matches.length < agents.length && (
          <p className="border-t px-3 py-2 text-xs text-muted-foreground tabular-nums">
            Showing {matches.length} of {agents.length} agents
          </p>
        )}
    </section>
  );
}
