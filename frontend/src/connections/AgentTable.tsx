import { useEffect, useRef, useState } from "react";
import { Search } from "lucide-react";
import { Input } from "@/components/ui/input";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { AgentTools, type AgentToolsProps } from "./AgentTools";
import { AgentAvatar } from "./AgentAvatar";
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
  const summary = `${set} of ${total} ${counted} set`;
  return (
    <>
      <span>
        <span aria-hidden="true" className="me-1.5">
          ·
        </span>{" "}
        {tools}
      </span>
      <span>
        <span aria-hidden="true" className="me-1.5">
          ·
        </span>{" "}
        {pending ? pendingLabel : total === 0 ? "No setup needed" : summary}
      </span>
    </>
  );
}

function AgentDetails(props: AgentToolsProps) {
  const { agent } = props;
  const services = agent.egress_services;
  const { navigation } = useConnectionsHost();
  return (
    <section
      id={`agent-tools-${agent.agent_name}`}
      aria-labelledby={`agent-${agent.agent_name}`}
      className="bg-muted/25"
    >
      <AgentTools {...props} />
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
  const { mcp } = actions;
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
        nameId={`agent-${agent.agent_name}`}
        icon={
          <AgentAvatar
            agent={agent}
            className="size-10 rounded-full border-0 outline-none"
          />
        }
        onToggle={() => toggle(agent.agent_name)}
        summary={
          <>
            <span>{agent.is_shared ? "Shared" : "Personal"}</span>
            <AgentSummary agent={agent} />
            {agent.services.some((service) => hasIssue(agent, service)) && (
              <IssueBadge />
            )}
            {!agent.can_use && <span>Credential management only</span>}
            {agent.can_use &&
              mcp.selection?.enabled &&
              !agent.mcp_available && <span>MindRoom only</span>}
            {!open && hint && (
              <span className="basis-full">Matches {hint}</span>
            )}
          </>
        }
      />
    );
  };
  const empty =
    agents.length === 0
      ? "No agents are available on this server."
      : "No agents match your search.";
  const dir =
    globalThis.document?.documentElement.dir === "rtl" ? "rtl" : "ltr";
  const segments =
    "h-auto max-w-full items-stretch gap-0.5 self-start rounded-[10px] p-0.5";
  const segment =
    "min-h-11 min-w-0 flex-1 rounded-[8px] px-2 text-center text-[0.8125rem] wrap-anywhere whitespace-normal data-[state=on]:font-semibold data-[state=on]:shadow-none @md:pointer-fine:min-h-9";
  return (
    <section
      className="@container min-w-0 space-y-3"
      aria-label="Agent connections"
    >
      <div className="flex min-w-0 flex-wrap items-stretch gap-2">
        <div className="relative min-w-0 grow basis-64">
          <Search
            className="absolute start-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
          <Input
            type="search"
            aria-label="Search agents, tools, or services"
            placeholder="Agents, tools, services"
            className="connections-search h-full min-h-11 ps-9 @md:pointer-fine:min-h-10"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </div>
        <ToggleGroup
          type="single"
          aria-label="Group connections by"
          dir={dir}
          value={grouping}
          onValueChange={updateGrouping}
          className={`${segments} grow @lg:grow-0`}
        >
          <ToggleGroupItem value="agent" className={segment}>
            By agent
          </ToggleGroupItem>
          <ToggleGroupItem value="service" className={segment}>
            By service
          </ToggleGroupItem>
        </ToggleGroup>
      </div>
      <ToggleGroup
        type="single"
        aria-label="Filter agents"
        dir={dir}
        value={scope}
        onValueChange={(next) => next && setScope(next)}
        className={`${segments} w-full @md:w-auto`}
      >
        {Object.entries(
          mcp.selection?.enabled
            ? { ...agentScopes, exposed: "On MCP gateway" }
            : agentScopes,
        ).map(([value, label]) => (
          <ToggleGroupItem key={value} value={value} className={segment}>
            {label}
          </ToggleGroupItem>
        ))}
      </ToggleGroup>
      <div className="connections-directory overflow-clip rounded-[12px] border bg-card">
        {grouping === "service" ? (
          <ServiceDirectory
            agents={agents}
            scoped={scoped}
            query={query}
            agentLabel={agentLabel}
            hasIssue={hasIssue}
            {...actions}
          />
        ) : (
          <>
            {matches.map(({ agent, hint }) => (
              <article
                key={agent.agent_name}
                ref={agent.agent_name === agentName ? linkedRow : undefined}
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
              <p className="px-4 py-8 text-center text-sm text-muted-foreground">
                {empty}
              </p>
            )}
          </>
        )}
      </div>
      {grouping === "agent" &&
        matches.length > 0 &&
        matches.length < agents.length && (
          <p className="px-1 text-xs text-muted-foreground tabular-nums">
            Showing {matches.length} of {agents.length} agents
          </p>
        )}
    </section>
  );
}
