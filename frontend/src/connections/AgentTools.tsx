import { useState } from "react";
import { ChevronRight } from "lucide-react";
import {
  matchingOtherTools,
  serviceSearchMatches,
} from "./ConnectionDirectory";
import { ConnectionServiceRows } from "./ConnectionServiceRows";
import { ConsentGroupConnect } from "./ConsentGroupConnect";
import {
  DirectoryCell,
  DirectoryInset,
  DirectoryTable,
  gatewayHeading,
  toolHeadings,
} from "./DirectoryTable";
import { ToolExposure, ToolName } from "./ToolRow";
import type { AgentConnections, ConnectionStatus } from "./types";
import type { McpSelectionState } from "./useMcpSelection";

export interface AgentToolsProps {
  agent: AgentConnections;
  agentLabel: string;
  query: string;
  mcp: McpSelectionState;
  refreshVersion: number;
  onConnectionChange: () => void;
  onAccountStatus?: (
    agentName: string,
    provider: string,
    status: ConnectionStatus | null,
  ) => void;
}

function OtherTools({
  agent,
  agentLabel,
  mcp,
  tools,
  columns,
  defaultOpen,
}: Pick<AgentToolsProps, "agent" | "agentLabel" | "mcp"> & {
  tools: AgentConnections["tools"];
  columns: number;
  defaultOpen: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const gateway = mcp.selection?.enabled === true;
  return (
    <>
      <DirectoryInset columns={columns}>
        <button
          type="button"
          className="flex min-h-11 w-full flex-wrap items-center gap-x-2 gap-y-0.5 px-3 py-2 text-start text-sm hover:bg-muted/50 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring"
          aria-expanded={open}
          aria-label={`Other tools for ${agentLabel}`}
          onClick={() => setOpen((shown) => !shown)}
        >
          <ChevronRight
            className={`size-4 shrink-0 ${open ? "rotate-90 text-primary" : "text-muted-foreground rtl:rotate-180"}`}
            aria-hidden="true"
          />
          <span className="font-medium">Other tools</span>
          <span className="text-xs text-muted-foreground tabular-nums">
            {tools.length}
          </span>
          <span className="text-xs text-muted-foreground">
            No browser sign-in
          </span>
        </button>
      </DirectoryInset>
      {open &&
        tools.map((tool) => {
          const exposure = (
            <ToolExposure
              agent={agent}
              agentLabel={agentLabel}
              tool={tool}
              mcp={mcp}
            />
          );
          return (
            <tr key={tool.name} role="row">
              <th
                role="rowheader"
                scope="row"
                className="directory-tool text-sm font-normal"
              >
                <ToolName tool={tool} />
                {!gateway && exposure}
              </th>
              <DirectoryCell>{null}</DirectoryCell>
              {gateway && (
                <DirectoryCell label={gatewayHeading}>{exposure}</DirectoryCell>
              )}
              <DirectoryCell>{null}</DirectoryCell>
            </tr>
          );
        })}
    </>
  );
}

export function AgentTools({
  agent,
  agentLabel,
  query,
  mcp,
  refreshVersion,
  onConnectionChange,
  onAccountStatus,
}: AgentToolsProps) {
  const headings = toolHeadings("Tool", mcp.selection?.enabled === true);
  const { tools: other, filtered } = matchingOtherTools(agent, query);
  const services = agent.services.filter(
    (service) => !query || serviceSearchMatches(agent, service, query),
  );
  return (
    <>
      {!services.length && !agent.tools.length && (
        <p className="px-4 py-5 text-sm text-muted-foreground">
          No tools are available for this agent yet.
        </p>
      )}
      <ConsentGroupConnect
        agent={agent}
        agentLabel={agentLabel}
        relevantProviders={
          query ? new Set(services.map(({ provider }) => provider)) : undefined
        }
        onConnectionChange={onConnectionChange}
      />
      {(services.length > 0 || other.length > 0) && (
        <DirectoryTable label={`${agentLabel} tools`} headings={headings}>
          {services.map((service) => (
            <ConnectionServiceRows
              key={service.provider}
              agent={agent}
              agentLabel={agentLabel}
              service={service}
              byService={false}
              mcp={mcp}
              refreshVersion={refreshVersion}
              onConnectionChange={onConnectionChange}
              onStatus={onAccountStatus}
            />
          ))}
          {other.length > 0 && (
            <OtherTools
              key={filtered ? query : ""}
              agent={agent}
              agentLabel={agentLabel}
              mcp={mcp}
              tools={other}
              columns={headings.length}
              defaultOpen={filtered}
            />
          )}
        </DirectoryTable>
      )}
    </>
  );
}
