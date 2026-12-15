import { useCallback, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { ConnectionServiceRows } from "./ConnectionServiceRows";
import { useConnectionsHost } from "./connectionsHost";
import { ConsentGroupConnect } from "./ConsentGroupConnect";
import { STACKED, STACKED_CELL, STACKED_LABEL } from "./stackedTable";
import { ToolExposure, ToolName } from "./ToolRow";
import type { AgentConnections, ConnectionStatus } from "./types";
import type { McpSelectionState } from "./useMcpSelection";

export function AgentTools({
  agent,
  mcp,
  refreshVersion,
  onConnectionChange,
  onAccountStatus,
}: {
  agent: AgentConnections;
  mcp: McpSelectionState;
  refreshVersion: number;
  onConnectionChange: () => void;
  /** Told each time one of the agent's account statuses loads. */
  onAccountStatus?: (
    agentName: string,
    provider: string,
    status: ConnectionStatus,
  ) => void;
}) {
  const { embedded } = useConnectionsHost();
  const stacked = embedded
    ? {
        table: "@max-xl:block",
        head: "@max-xl:sr-only",
        body: "@max-xl:block",
        row: "@max-xl:block",
      }
    : STACKED;
  const cell = embedded ? "@max-xl:block" : STACKED_CELL;
  const [otherOpen, setOtherOpen] = useState(false);
  const [statuses, setStatuses] = useState<Record<string, ConnectionStatus>>(
    {},
  );
  // Stable, because each service row reloads its status whenever this changes.
  const onStatus = useCallback(
    (agentName: string, provider: string, status: ConnectionStatus) => {
      setStatuses((known) => ({ ...known, [provider]: status }));
      onAccountStatus?.(agentName, provider, status);
    },
    [onAccountStatus],
  );
  const otherTools = agent.tools.filter((tool) => tool.provider === null);
  if (!agent.tools.length)
    return (
      <p className="px-6 py-5 text-sm text-muted-foreground">
        No tools are available for this agent yet.
      </p>
    );
  return (
    <div
      className={
        embedded
          ? "min-w-0 [&>div_button]:max-w-full [&>div_button]:wrap-anywhere [&>div_button]:whitespace-normal"
          : "overflow-x-auto"
      }
    >
      <ConsentGroupConnect
        agent={agent}
        statuses={statuses}
        onConnectionChange={onConnectionChange}
      />
      <table
        aria-label={`${agent.agent_display_name} tools`}
        role="table"
        className={`w-full text-sm ${embedded ? "table-fixed" : "sm:min-w-[640px]"} ${stacked.table}`}
      >
        <thead
          role="rowgroup"
          className={`text-start text-xs text-muted-foreground ${stacked.head}`}
        >
          <tr role="row">
            <th
              scope="col"
              role="columnheader"
              className={`w-[44%] py-3 font-medium ${embedded ? "px-3" : "px-5"}`}
            >
              Tool
            </th>
            {/* Inset like the agent table's cells, so Connection lines up with Tools & connections above it. */}
            <th
              scope="col"
              role="columnheader"
              className={`py-3 font-medium ${embedded ? "w-[30%] px-3" : "w-[25%] px-5"}`}
            >
              Connection
            </th>
            {!embedded && (
              <th scope="col" className="w-[15%] px-4 py-3 font-medium">
                MCP gateway
              </th>
            )}
            <th
              scope="col"
              role="columnheader"
              className={`py-3 text-end font-medium ${embedded ? "px-3" : "px-5"}`}
            >
              Actions
            </th>
          </tr>
        </thead>
        <tbody role="rowgroup" className={stacked.body}>
          {agent.services.map((service) => (
            <ConnectionServiceRows
              key={service.provider}
              agent={agent}
              service={service}
              mcp={mcp}
              refreshVersion={refreshVersion}
              onConnectionChange={onConnectionChange}
              onStatus={onStatus}
            />
          ))}
          {otherTools.length > 0 && (
            <>
              <tr
                role="row"
                className={`border-t border-border/60 ${stacked.row}`}
              >
                <td role="cell" colSpan={embedded ? 3 : 4} className={cell}>
                  <button
                    type="button"
                    className={`flex min-h-11 w-full flex-wrap items-center gap-2 py-3 text-start text-sm hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring ${embedded ? "px-3" : "px-5"}`}
                    aria-expanded={otherOpen}
                    aria-label={`Other tools for ${agent.agent_display_name}`}
                    onClick={() => setOtherOpen((open) => !open)}
                  >
                    {otherOpen ? (
                      <ChevronDown className="h-4 w-4" aria-hidden="true" />
                    ) : (
                      <ChevronRight
                        className="h-4 w-4 rtl:rotate-180"
                        aria-hidden="true"
                      />
                    )}
                    <span className="font-medium">Other tools</span>
                    <span className="rounded-md bg-muted px-1.5 py-0.5 text-xs text-muted-foreground">
                      {otherTools.length}
                    </span>
                    <span className="ms-2 text-xs text-muted-foreground">
                      No additional setup
                    </span>
                  </button>
                </td>
              </tr>
              {otherOpen &&
                otherTools.map((tool) => (
                  <tr
                    key={tool.name}
                    role="row"
                    className={`border-t border-border/60 ${stacked.row} ${embedded ? "@max-xl:py-2" : "max-sm:py-2"}`}
                  >
                    <th
                      scope="row"
                      role="rowheader"
                      className={`text-start font-normal ${cell} ${embedded ? "px-3 py-2.5 [&_p[title]]:wrap-anywhere [&_p[title]]:whitespace-normal @max-xl:py-1" : "px-5 py-3 max-sm:px-4 max-sm:py-1"}`}
                    >
                      <ToolName tool={tool} />
                    </th>
                    <td
                      role="cell"
                      data-label="Connection"
                      className={`text-xs text-muted-foreground ${cell} ${embedded ? "px-3 py-2.5 @max-xl:ps-14 @max-xl:py-1" : `px-5 py-3 ${STACKED_LABEL} max-sm:px-4 max-sm:py-1`}`}
                    >
                      No setup needed
                    </td>
                    {!embedded && (
                      <td
                        data-label="MCP gateway"
                        className={`px-4 py-3 ${STACKED_CELL} ${STACKED_LABEL} max-sm:py-1`}
                      >
                        <ToolExposure agent={agent} tool={tool} mcp={mcp} />
                      </td>
                    )}
                    <td
                      className={embedded ? "@max-xl:hidden" : "max-sm:hidden"}
                    />
                  </tr>
                ))}
            </>
          )}
        </tbody>
      </table>
    </div>
  );
}
