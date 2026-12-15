import { useId, useState, type ReactNode } from "react";
import { ChevronDown, ChevronRight, CircleAlert } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { AgentTools, type AgentToolsProps } from "./AgentTools";
import { ConnectionIcon } from "./ConnectionIcon";
import { ToolName } from "./ToolRow";
import type { AgentConnections, ConnectionService } from "./types";

const includes = (query: string, ...names: string[]) =>
  names.some((name) => name.toLowerCase().includes(query));

const matchesAgent = (agent: AgentConnections, query: string) =>
  includes(query, agent.agent_name, agent.agent_display_name);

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
    agent.egress_services?.find((service) =>
      includes(
        query,
        service.name,
        service.display_name,
        ...service.rules.map((rule) => rule.host),
      ),
    )?.display_name;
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
  describedBy,
  onToggle,
  compact,
  summary,
  children,
}: {
  label: string;
  open: boolean;
  controls: string;
  describedBy?: string;
  onToggle: () => void;
  compact?: boolean;
  summary?: ReactNode;
  children: ReactNode;
}) {
  const Chevron = open ? ChevronDown : ChevronRight;
  const summaryId = useId();
  const description = [describedBy, summary ? summaryId : undefined]
    .filter(Boolean)
    .join(" ");
  return (
    <button
      type="button"
      aria-label={`${open ? "Collapse" : "Expand"} ${label}`}
      aria-expanded={open}
      aria-controls={open ? controls : undefined}
      aria-describedby={description || undefined}
      onClick={onToggle}
      className={`flex w-full items-center gap-2 rounded-md text-start text-sm wrap-anywhere outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring ${compact ? "" : "min-h-14 px-3 py-2.5 hover:bg-muted/40 @md:px-4"}`}
    >
      <span className="flex min-w-0 flex-1 items-center gap-2.5">
        {children}
      </span>
      {summary && (
        <span
          id={summaryId}
          className="flex max-w-[48%] flex-wrap items-center justify-end gap-x-2 gap-y-1 text-end text-xs text-muted-foreground tabular-nums"
        >
          {summary}
        </span>
      )}
      <Chevron
        className={`size-4 shrink-0 text-muted-foreground ${compact ? "order-first" : ""} ${open ? "" : "rtl:rotate-180"}`}
        aria-hidden="true"
      />
    </button>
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
  const noSignInTools = query
    ? scoped.flatMap((agent) =>
        agent.tools
          .filter(
            (tool) =>
              tool.provider === null &&
              (matchesAgent(agent, query) ||
                includes(query, tool.name, tool.display_name)),
          )
          .map((tool) => ({ agent, tool })),
      )
    : [];
  if (!results.length && !noSignInTools.length)
    return (
      <p className="rounded-xl border bg-card p-8 text-center text-sm text-muted-foreground">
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
          <article
            key={provider}
            className="rounded-xl border bg-card shadow-sm"
          >
            <h3>
              <DirectoryDisclosure
                label={label}
                open={open}
                controls={controls}
                onToggle={() => setExpanded(open ? undefined : provider)}
                summary={
                  <>
                    {grants.some(({ agent, service }) =>
                      hasIssue(agent, service),
                    ) && <IssueBadge />}
                    {grants.every(
                      ({ service }) => service.connected !== undefined,
                    ) &&
                      connected > 0 && (
                        <Badge variant="secondary">
                          {connected}/{grants.length} connected
                        </Badge>
                      )}
                  </>
                }
              >
                <ConnectionIcon
                  names={[provider, service.display_name]}
                  iconName={service.icon}
                  className="size-9 rounded-lg [&_svg]:size-4"
                />
                <span className="min-w-0">
                  <span className="block font-medium">{label}</span>
                  <span className="block text-xs text-muted-foreground">
                    {grants.length} {grants.length === 1 ? "agent" : "agents"}
                  </span>
                </span>
              </DirectoryDisclosure>
            </h3>
            {open && (
              <section id={controls} aria-label={label}>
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
      {noSignInTools.length > 0 && (
        <section
          aria-labelledby={`${id}-no-sign-in`}
          className="rounded-xl border bg-card shadow-sm"
        >
          <h3
            id={`${id}-no-sign-in`}
            className="px-4 py-2.5 text-xs text-muted-foreground"
          >
            No sign-in needed
          </h3>
          <ul className="divide-y divide-border/60 border-t border-border/60">
            {noSignInTools.map(({ agent, tool }) => (
              <li
                key={`${agent.agent_name}:${tool.name}`}
                className="flex min-w-0 flex-wrap items-center justify-between gap-x-3 gap-y-1 px-4 py-2.5 text-sm"
              >
                <ToolName tool={tool} />
                <span className="text-xs wrap-anywhere text-muted-foreground">
                  {agentLabel(agent)}
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}
