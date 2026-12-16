import { useId, useState, type ReactNode } from "react";
import { ChevronDown, ChevronRight, CircleAlert } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { AgentTools, type AgentToolsProps } from "./AgentTools";
import { ConnectionIcon } from "./ConnectionIcon";
import { ConnectionsLink } from "./ConnectionsLink";
import { ToolName } from "./ToolRow";
import { useConnectionsHost } from "./connectionsHost";
import type { AgentConnections, ConnectionService } from "./types";

const includes = (query: string, ...names: string[]) =>
  names.some((name) => name.toLowerCase().includes(query));

const matchesAgent = (agent: AgentConnections, query: string) =>
  includes(query, agent.agent_name, agent.agent_display_name);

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
  onToggle,
  summary,
  icon,
}: {
  label: string;
  open: boolean;
  controls: string;
  nameId?: string;
  onToggle: () => void;
  summary: ReactNode;
  icon: ReactNode;
}) {
  const Chevron = open ? ChevronDown : ChevronRight;
  const summaryId = useId();
  return (
    <Button
      type="button"
      variant="ghost"
      aria-label={`${open ? "Collapse" : "Expand"} ${label}`}
      aria-expanded={open}
      aria-controls={open ? controls : undefined}
      aria-describedby={summaryId}
      onClick={onToggle}
      className="flex h-auto min-h-[4.5rem] w-full justify-start gap-3 rounded-none px-4 py-3 text-start font-normal wrap-anywhere whitespace-normal hover:bg-muted/45 focus-visible:ring-inset focus-visible:ring-offset-0 aria-expanded:bg-muted/35 @md:gap-3.5 @md:px-5"
    >
      {icon}
      <span className="min-w-0 flex-1 space-y-0.5">
        <bdi
          id={nameId}
          className="block text-base leading-tight font-semibold"
        >
          {label}
        </bdi>
        <span
          id={summaryId}
          className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[0.8125rem] text-muted-foreground tabular-nums"
        >
          {summary}
        </span>
      </span>
      <Chevron
        className={`size-4 shrink-0 text-muted-foreground ${open ? "" : "rtl:rotate-180"}`}
        aria-hidden="true"
      />
    </Button>
  );
}

interface Grant {
  agent: AgentConnections;
  service: ConnectionService;
}

export function ServiceDirectory({
  agents,
  scoped,
  query,
  agentLabel,
  hasIssue,
  ...actions
}: Omit<
  AgentToolsProps,
  "agent" | "agentLabel" | "byService" | "visibleProviders"
> & {
  agents: AgentConnections[];
  scoped: AgentConnections[];
  query: string;
  agentLabel: (agent: AgentConnections) => string;
  hasIssue: (agent: AgentConnections, service: ConnectionService) => boolean;
}) {
  const [expanded, setExpanded] = useState<string>();
  const id = useId();
  const { navigation } = useConnectionsHost();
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
  // Keep searchable non-provider results agent-scoped, outside the provider grants.
  const otherMatches = query
    ? scoped.flatMap((agent) => [
        ...agent.tools
          .filter(
            (tool) =>
              tool.provider === null &&
              (matchesAgent(agent, query) ||
                includes(query, tool.name, tool.display_name)),
          )
          .map((tool) => ({ agent, tool })),
        ...matchingKeyServices(agent, query).map((keyService) => ({
          agent,
          keyService,
        })),
      ])
    : [];
  if (!results.length && !otherMatches.length)
    return (
      <p className="px-4 py-8 text-center text-sm text-muted-foreground text-pretty">
        {query
          ? "No services or tools match your search."
          : providers.size
            ? "No services with a sign-in match."
            : "No tool accounts are available."}
        {!query &&
          " Switch to By agent for tools that don’t need a sign-in, or open Agent Keys for command access."}
      </p>
    );
  return (
    <>
      {results.map(({ provider, service, grants }) => {
        const label = directoryLabel(service.display_name, provider, labels);
        const open = expanded === provider;
        const controls = `${id}-${encodeURIComponent(provider)}`;
        const connected = grants.filter(
          ({ service }) => service.connected === true,
        ).length;
        return (
          <article key={provider}>
            <h3>
              <DirectoryDisclosure
                label={label}
                open={open}
                controls={controls}
                onToggle={() => setExpanded(open ? undefined : provider)}
                icon={
                  <ConnectionIcon
                    names={[provider, service.display_name]}
                    iconName={service.icon}
                    className="size-10 rounded-full bg-muted ring-0 [&_svg]:size-5"
                  />
                }
                summary={
                  <>
                    <bdi>
                      {grants.length} {grants.length === 1 ? "agent" : "agents"}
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
                  </>
                }
              />
            </h3>
            {open && (
              <section id={controls} aria-label={label} className="bg-muted/25">
                {grants.map(({ agent }) => (
                  <AgentTools
                    key={agent.agent_name}
                    agent={agent}
                    agentLabel={agentLabel(agent)}
                    byService
                    visibleProviders={new Set([provider])}
                    {...actions}
                  />
                ))}
              </section>
            )}
          </article>
        );
      })}
      {otherMatches.length > 0 && (
        <section aria-labelledby={`${id}-no-sign-in`}>
          <h3
            id={`${id}-no-sign-in`}
            className="px-4 py-2.5 text-xs text-muted-foreground"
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
