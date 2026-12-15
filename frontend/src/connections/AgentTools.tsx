import { useCallback, useState } from "react";
import { ChevronRight } from "lucide-react";
import { ConnectionServiceRows } from "./ConnectionServiceRows";
import { useConnectionsHost } from "./connectionsHost";
import { ConsentGroupConnect } from "./ConsentGroupConnect";
import { STACKED, STACKED_CELL, STACKED_LABEL } from "./stackedTable";
import { McpAgentChoice, ToolExposure, ToolName } from "./ToolRow";
import type {
  AgentConnections,
  ConnectionStatus,
  ConnectionTool,
} from "./types";
import type { McpSelectionState } from "./useMcpSelection";

export interface AgentToolsProps {
  agent: AgentConnections;
  agentLabel: string;
  byService?: boolean;
  /** Omitted for a full list. Checks may include other members of a displayed consent group. */
  visibleProviders?: ReadonlySet<string>;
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
  embedded,
}: Pick<AgentToolsProps, "agent" | "agentLabel" | "mcp"> & {
  tools: ConnectionTool[];
  embedded: boolean;
}) {
  const [open, setOpen] = useState(false);
  const heading = (
    <button
      type="button"
      className="flex min-h-11 w-full flex-wrap items-center gap-2 px-4 py-3 text-start text-sm hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
      aria-expanded={open}
      aria-label={`Other tools for ${agentLabel}`}
      onClick={() => setOpen((shown) => !shown)}
    >
      <ChevronRight
        className={`size-4 ${open ? "rotate-90" : "rtl:rotate-180"}`}
        aria-hidden="true"
      />
      <span className="font-medium">Other tools</span>
      <span className="rounded-md bg-muted px-1.5 py-0.5 text-xs text-muted-foreground">
        {tools.length}
      </span>
      <span className="ms-2 text-xs text-muted-foreground">
        No additional setup
      </span>
    </button>
  );
  if (embedded)
    return (
      <div className="border-t border-border/60">
        {heading}
        {open && (
          <ul className="divide-y divide-border/60">
            {tools.map((tool) => (
              <li
                key={tool.name}
                className="flex items-center justify-between gap-3 px-4 py-2.5 text-sm"
              >
                <ToolName tool={tool} />
                {mcp.selection?.enabled && (
                  <ToolExposure agent={agent} tool={tool} mcp={mcp} />
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    );
  return (
    <>
      <tr role="row" className={`border-t border-border/60 ${STACKED.row}`}>
        <td role="cell" colSpan={4} className={STACKED_CELL}>
          {heading}
        </td>
      </tr>
      {open &&
        tools.map((tool) => (
          <tr
            key={tool.name}
            role="row"
            className={`border-t border-border/60 ${STACKED.row} max-sm:py-2`}
          >
            <th
              scope="row"
              className={`px-5 py-3 text-start font-normal ${STACKED_CELL} max-sm:px-4 max-sm:py-1`}
            >
              <ToolName tool={tool} />
            </th>
            <td
              role="cell"
              data-label="Connection"
              className={`px-5 py-3 text-xs text-muted-foreground ${STACKED_CELL} ${STACKED_LABEL} max-sm:px-4 max-sm:py-1`}
            >
              No setup needed
            </td>
            <td
              role="cell"
              data-label="MCP gateway"
              className={`px-4 py-3 ${STACKED_CELL} ${STACKED_LABEL} max-sm:py-1`}
            >
              <ToolExposure agent={agent} tool={tool} mcp={mcp} />
            </td>
            <td className="max-sm:hidden" />
          </tr>
        ))}
    </>
  );
}

export function AgentTools({
  agent,
  agentLabel,
  byService = false,
  visibleProviders,
  mcp,
  refreshVersion,
  onConnectionChange,
  onAccountStatus,
}: AgentToolsProps) {
  const { embedded } = useConnectionsHost();
  const [statuses, setStatuses] = useState<
    Partial<Record<string, ConnectionStatus>>
  >({});
  // Stable, because each service reloads its status whenever this changes.
  const onStatus = useCallback(
    (agentName: string, provider: string, status: ConnectionStatus | null) => {
      setStatuses((known) => ({ ...known, [provider]: status ?? undefined }));
      onAccountStatus?.(agentName, provider, status);
    },
    [onAccountStatus],
  );
  const other =
    !byService && agent.tools.filter((tool) => tool.provider === null);
  const visible = (provider: string) =>
    !visibleProviders || visibleProviders.has(provider);
  const groups = new Set(
    agent.services.flatMap((service) =>
      visible(service.provider) && service.can_manage && service.consent_group
        ? [service.consent_group.key]
        : [],
    ),
  );
  const services = agent.services.filter(
    (service) =>
      visible(service.provider) ||
      (service.can_manage &&
        service.consent_group &&
        groups.has(service.consent_group.key)),
  );
  const accounts = services.map((service) => {
    const inspectOnly = !visible(service.provider);
    return (
      <ConnectionServiceRows
        // Keep checking grouped status without keeping a hidden action alive.
        key={`${service.provider}:${inspectOnly ? "status" : "action"}`}
        agent={agent}
        agentLabel={agentLabel}
        service={service}
        byService={byService}
        inspectOnly={inspectOnly}
        mcp={mcp}
        refreshVersion={refreshVersion}
        onConnectionChange={onConnectionChange}
        onStatus={onStatus}
      />
    );
  });
  if (!services.length && !agent.tools.length)
    return (
      <p className="px-4 py-5 text-sm text-muted-foreground">
        No tools are available for this agent yet.
      </p>
    );
  const groupConnect = (
    <ConsentGroupConnect
      agent={agent}
      agentLabel={agentLabel}
      relevantProviders={visibleProviders}
      statuses={statuses}
      onConnectionChange={onConnectionChange}
    />
  );
  const otherTools = other && other.length > 0 && (
    <OtherTools
      agent={agent}
      agentLabel={agentLabel}
      mcp={mcp}
      tools={other}
      embedded={Boolean(embedded)}
    />
  );
  if (embedded)
    return (
      <div className="min-w-0">
        {groupConnect}
        {accounts}
        {otherTools}
        {!byService && mcp.selection?.enabled && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 px-4 py-3 text-sm">
            <h3 className="font-medium">MCP gateway</h3>
            <McpAgentChoice agent={agent} mcp={mcp} />
          </div>
        )}
      </div>
    );
  return (
    <div className="overflow-x-auto">
      {groupConnect}
      <table
        aria-label={`${agentLabel} tools`}
        role="table"
        className={`w-full text-sm sm:min-w-[640px] ${STACKED.table}`}
      >
        <thead
          role="rowgroup"
          className={`text-start text-xs text-muted-foreground ${STACKED.head}`}
        >
          <tr role="row">
            <th scope="col" className="w-[44%] px-5 py-3 font-medium">
              Tool
            </th>
            <th scope="col" className="w-[25%] px-5 py-3 font-medium">
              Connection
            </th>
            <th scope="col" className="w-[15%] px-4 py-3 font-medium">
              MCP gateway
            </th>
            <th scope="col" className="px-5 py-3 text-end font-medium">
              Actions
            </th>
          </tr>
        </thead>
        <tbody role="rowgroup" className={STACKED.body}>
          {accounts}
          {otherTools}
        </tbody>
      </table>
    </div>
  );
}
