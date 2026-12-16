import { ConnectionServiceRows } from "./ConnectionServiceRows";
import { ConsentGroupConnect } from "./ConsentGroupConnect";
import {
  DirectoryCell,
  DirectoryTable,
  accountHeading,
  gatewayHeading,
  toolHeadings,
} from "./DirectoryTable";
import { ToolExposure, ToolName } from "./ToolRow";
import type { AgentConnections, ConnectionStatus } from "./types";
import type { McpSelectionState } from "./useMcpSelection";

export interface AgentToolsProps {
  agent: AgentConnections;
  agentLabel: string;
  /** Omitted for a full list. */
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

export function AgentTools({
  agent,
  agentLabel,
  visibleProviders,
  mcp,
  refreshVersion,
  onConnectionChange,
  onAccountStatus,
}: AgentToolsProps) {
  const gateway = mcp.selection?.enabled === true;
  const other = agent.tools.filter((tool) => tool.provider === null);
  const services = agent.services.filter(
    ({ provider }) => !visibleProviders || visibleProviders.has(provider),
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
        relevantProviders={visibleProviders}
        onConnectionChange={onConnectionChange}
      />
      {(services.length > 0 || other.length > 0) && (
        <DirectoryTable
          label={`${agentLabel} tools`}
          headings={toolHeadings("Tool", gateway)}
        >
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
          {other.map((tool) => {
            const exposure = (
              <ToolExposure agent={agent} tool={tool} mcp={mcp} />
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
                <DirectoryCell label={accountHeading}>
                  <span className="text-xs text-muted-foreground">
                    No setup needed
                  </span>
                </DirectoryCell>
                {gateway && (
                  <DirectoryCell label={gatewayHeading}>
                    {exposure}
                  </DirectoryCell>
                )}
                <DirectoryCell>{null}</DirectoryCell>
              </tr>
            );
          })}
        </DirectoryTable>
      )}
    </>
  );
}
