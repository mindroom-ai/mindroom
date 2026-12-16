import { Fragment, useId, useState, type ReactNode } from "react";
import { ChevronRight, CircleAlert } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { AgentToolsProps } from "./AgentTools";
import { ConnectionIcon } from "./ConnectionIcon";
import { ConnectionServiceRows } from "./ConnectionServiceRows";
import { ConnectionsLink } from "./ConnectionsLink";
import { ConsentGroupConnect } from "./ConsentGroupConnect";
import {
  DirectoryCell,
  DirectoryInset,
  DirectoryTable,
  toolHeadings,
} from "./DirectoryTable";
import { ToolName } from "./ToolRow";
import { useConnectionsHost } from "./connectionsHost";
import type { AgentConnections, ConnectionService } from "./types";

const includes = (query: string, ...names: string[]) =>
  names.some((name) => name.toLowerCase().includes(query));

const matchesAgent = (agent: AgentConnections, query: string) =>
  includes(query, agent.agent_name, agent.agent_display_name);

export function matchingOtherTools(agent: AgentConnections, query: string) {
  const filtered = query !== "" && !matchesAgent(agent, query);
  return {
    filtered,
    tools: agent.tools.filter(
      (tool) =>
        tool.provider === null &&
        (!filtered || includes(query, tool.name, tool.display_name)),
    ),
  };
}

const matchingKeyServices = (agent: AgentConnections, query: string) =>
  agent.egress_services?.filter(
    (service) =>
      matchesAgent(agent, query) ||
      includes(
        query,
        service.name,
        service.display_name,
        ...service.rules.map(({ host }) => host),
      ),
  ) ?? [];

export function serviceSearchMatches(
  agent: AgentConnections,
  service: ConnectionService,
  query: string,
): boolean {
  return (
    matchesAgent(agent, query) ||
    includes(query, service.provider, service.display_name) ||
    agent.tools.some(
      (tool) =>
        tool.provider === service.provider &&
        includes(query, tool.name, tool.display_name),
    )
  );
}

export function agentSearchMatch(
  agent: AgentConnections,
  query: string,
): { hint?: string } | null {
  if (matchesAgent(agent, query)) return {};
  const hint =
    agent.services.find((service) =>
      includes(query, service.provider, service.display_name),
    )?.display_name ??
    agent.tools.find((tool) => includes(query, tool.name, tool.display_name))
      ?.display_name ??
    matchingKeyServices(agent, query)[0]?.display_name;
  return hint === undefined ? null : { hint };
}

export function directoryLabel(
  label: string,
  id: string,
  labels: readonly string[],
) {
  return labels.filter((other) => other === label).length > 1 && label !== id
    ? `${label} (${id})`
    : label;
}

export function IssueBadge() {
  return (
    <Badge
      variant="secondary"
      className="gap-1 whitespace-normal bg-amber-500/12 text-amber-800 dark:text-amber-300"
    >
      <CircleAlert className="size-3 shrink-0" aria-hidden="true" />
      Needs attention
    </Badge>
  );
}

export function DirectoryDisclosure({
  label,
  open,
  controls,
  nameId,
  summaryId,
  onToggle,
  caption,
  icon,
}: {
  label: string;
  open: boolean;
  controls: string;
  nameId?: string;
  summaryId: string;
  onToggle: () => void;
  caption?: string;
  icon: ReactNode;
}) {
  const captionId = useId();
  return (
    <Button
      type="button"
      variant="ghost"
      aria-label={`${open ? "Collapse" : "Expand"} ${label}`}
      aria-expanded={open}
      aria-controls={open ? controls : undefined}
      aria-describedby={caption ? `${captionId} ${summaryId}` : summaryId}
      onClick={onToggle}
      className="flex h-auto min-h-11 w-full justify-start gap-2 px-0 py-0 text-start font-normal wrap-anywhere whitespace-normal hover:bg-transparent focus-visible:ring-offset-0"
    >
      <ChevronRight
        className={`size-4 shrink-0 ${open ? "rotate-90 text-primary" : "text-muted-foreground rtl:rotate-180"}`}
        aria-hidden="true"
      />
      {icon}
      <span className="min-w-0 flex-1 space-y-0.5">
        <bdi id={nameId} className="block text-sm leading-tight font-semibold">
          {label}
        </bdi>
        {caption && (
          <span id={captionId} className="block text-xs text-muted-foreground">
            {caption}
          </span>
        )}
      </span>
    </Button>
  );
}

interface Grant {
  agent: AgentConnections;
  service: ConnectionService;
}

export function serviceDirectoryResults(
  agents: AgentConnections[],
  scoped: AgentConnections[],
  query: string,
) {
  const providers = new Map<string, Grant[]>();
  for (const agent of agents) {
    for (const service of agent.services) {
      const grants = providers.get(service.provider) ?? [];
      grants.push({ agent, service });
      providers.set(service.provider, grants);
    }
  }
  const labels = [...providers.values()].map(
    ([{ service }]) => service.display_name,
  );
  const visibleAgents = new Set(scoped.map((agent) => agent.agent_name));
  const results = [...providers].flatMap(([provider, all]) => {
    const grants = all.filter(
      ({ agent, service }) =>
        visibleAgents.has(agent.agent_name) &&
        serviceSearchMatches(agent, service, query),
    );
    return grants.length ? [{ provider, service: all[0].service, grants }] : [];
  });
  return { results, labels, hasProviders: providers.size > 0 };
}

export function ServiceDirectory({
  directory: { results, labels, hasProviders },
  scoped,
  query,
  agentLabel,
  hasIssue,
  ...actions
}: Omit<AgentToolsProps, "agent" | "agentLabel" | "query"> & {
  directory: ReturnType<typeof serviceDirectoryResults>;
  scoped: AgentConnections[];
  query: string;
  agentLabel: (agent: AgentConnections) => string;
  hasIssue: (agent: AgentConnections, service: ConnectionService) => boolean;
}) {
  const [expanded, setExpanded] = useState<string>();
  const id = useId();
  const { navigation } = useConnectionsHost();
  const headings = toolHeadings(
    "Agent",
    actions.mcp.selection?.enabled === true,
  );
  const serviceSummary = "Agents & connections";
  // Keep searchable non-provider results agent-scoped, outside the provider grants.
  const otherMatches = query
    ? scoped.flatMap((agent) => [
        ...matchingOtherTools(agent, query).tools.map((tool) => ({
          agent,
          tool,
        })),
        ...matchingKeyServices(agent, query).map((keyService) => ({
          agent,
          keyService,
        })),
      ])
    : [];
  if (!results.length && !otherMatches.length)
    return (
      <p className="border-t px-4 py-8 text-center text-sm text-muted-foreground text-pretty">
        {query
          ? "No services or tools match your search."
          : hasProviders
            ? "No services with a sign-in match."
            : "No tool accounts are available."}
        {!query &&
          " Switch to By agent for tools that don’t need a sign-in, or open Agent Keys for command access."}
      </p>
    );
  return (
    <>
      {results.length > 0 && (
        <DirectoryTable
          primary
          label="Services"
          headings={["Service", serviceSummary]}
        >
          {results.map(({ provider, service, grants }) => {
            const label = directoryLabel(
              service.display_name,
              provider,
              labels,
            );
            const open = expanded === provider;
            const controls = `${id}-${encodeURIComponent(provider)}`;
            const summaryId = `${controls}-summary`;
            const connected = grants.filter(
              ({ service }) => service.connected === true,
            ).length;
            return (
              <Fragment key={provider}>
                <tr role="row" data-open={open}>
                  <th role="rowheader" scope="row">
                    <DirectoryDisclosure
                      label={label}
                      open={open}
                      controls={controls}
                      summaryId={summaryId}
                      onToggle={() => setExpanded(open ? undefined : provider)}
                      icon={
                        <ConnectionIcon
                          names={[provider, service.display_name]}
                          iconName={service.icon}
                          className="size-10 rounded-[10px] [&_svg]:size-5"
                        />
                      }
                    />
                  </th>
                  <DirectoryCell label={serviceSummary} id={summaryId}>
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-xs text-muted-foreground tabular-nums">
                      <bdi>
                        {grants.length}{" "}
                        {grants.length === 1 ? "agent" : "agents"}
                      </bdi>{" "}
                      {grants.every(
                        ({ service }) => service.connected !== undefined,
                      ) && (
                        <bdi>
                          {connected} of {grants.length} connected
                        </bdi>
                      )}
                      {grants.some(({ agent, service }) =>
                        hasIssue(agent, service),
                      ) && <IssueBadge />}
                    </div>
                  </DirectoryCell>
                </tr>
                {open && (
                  <DirectoryInset columns={2}>
                    <section id={controls} aria-label={label}>
                      <DirectoryTable
                        label={`${label} connections`}
                        headings={headings}
                      >
                        {grants.map(({ agent, service }) => (
                          <Fragment key={agent.agent_name}>
                            <DirectoryInset columns={headings.length}>
                              <ConsentGroupConnect
                                agent={agent}
                                agentLabel={agentLabel(agent)}
                                showAgentLabel
                                relevantProviders={new Set([provider])}
                                onConnectionChange={actions.onConnectionChange}
                              />
                            </DirectoryInset>
                            <ConnectionServiceRows
                              agent={agent}
                              agentLabel={agentLabel(agent)}
                              service={service}
                              byService
                              {...actions}
                              onStatus={actions.onAccountStatus}
                            />
                          </Fragment>
                        ))}
                      </DirectoryTable>
                    </section>
                  </DirectoryInset>
                )}
              </Fragment>
            );
          })}
        </DirectoryTable>
      )}
      {otherMatches.length > 0 && (
        <section aria-labelledby={`${id}-no-sign-in`}>
          <h3
            id={`${id}-no-sign-in`}
            className="border-t px-4 py-2.5 text-xs text-muted-foreground"
          >
            {otherMatches.some((match) => "keyService" in match)
              ? "Tools and Agent Keys"
              : "No sign-in needed"}
          </h3>
          <ul className="divide-y divide-border/60 border-t border-border/60">
            {otherMatches.map((match) => {
              const label = agentLabel(match.agent);
              const row =
                "tool" in match
                  ? `tool:${match.tool.name}`
                  : `key:${match.keyService.name}`;
              return (
                <li
                  key={`${match.agent.agent_name}:${row}`}
                  className="flex min-w-0 flex-wrap items-center justify-between gap-x-3 gap-y-1 px-4 py-2.5 text-sm"
                >
                  {"tool" in match ? (
                    <ToolName tool={match.tool} />
                  ) : navigation?.keysEnabled ? (
                    <ConnectionsLink
                      view="keys"
                      agentName={match.agent.agent_name}
                      aria-label={`${match.keyService.display_name}: Agent Keys for ${label}`}
                      className="min-h-11 content-center rounded-md text-start font-medium wrap-anywhere text-primary underline-offset-4 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      <bdi>{match.keyService.display_name}</bdi>
                    </ConnectionsLink>
                  ) : (
                    <bdi className="wrap-anywhere">
                      {match.keyService.display_name}
                    </bdi>
                  )}
                  <bdi className="text-xs wrap-anywhere text-muted-foreground">
                    {label}
                  </bdi>
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </>
  );
}
