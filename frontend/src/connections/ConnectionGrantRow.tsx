import type { ReactNode } from "react";
import { AgentAvatar } from "./AgentAvatar";
import { ConnectionIcon } from "./ConnectionIcon";
import {
  DirectoryCell,
  accountHeading,
  gatewayHeading,
} from "./DirectoryTable";
import { ToolExposure } from "./ToolRow";
import type {
  AgentConnections,
  ConnectionService,
  ConnectionTool,
} from "./types";
import type { McpSelectionState } from "./useMcpSelection";

/** Compact account presentation used on either axis of the directory. */
export function ConnectionGrantRow({
  agent,
  agentLabel,
  byService,
  service,
  tools,
  mcp,
  details,
  actions,
  children,
}: {
  agent: AgentConnections;
  agentLabel: string;
  byService: boolean;
  service: ConnectionService;
  tools: ConnectionTool[];
  mcp: McpSelectionState;
  details: ReactNode;
  actions: ReactNode;
  children: ReactNode;
}) {
  const gateway = mcp.selection?.enabled === true;
  return (
    <tr role="row">
      <th role="rowheader" scope="row" className="text-sm font-normal">
        <div className="flex min-w-0 items-start gap-2.5">
          {byService ? (
            <AgentAvatar
              agent={agent}
              className="size-8 rounded-lg outline-none"
            />
          ) : (
            <ConnectionIcon
              names={[service.provider, service.display_name]}
              iconName={service.icon}
              className="size-8 rounded-lg [&_svg]:size-[1.125rem]"
            />
          )}
          <div className="min-w-0 space-y-1">
            <bdi className="block leading-tight font-semibold">
              {byService ? agentLabel : service.display_name}
            </bdi>
            {tools.map((tool) => {
              const name =
                tool.display_name !== service.display_name && tool.display_name;
              const showAccess =
                !gateway &&
                (!agent.can_use || !agent.mcp_available || !tool.mcp_available);
              return (
                (name || tool.description || showAccess) && (
                  <p key={tool.name} className="text-xs text-muted-foreground">
                    {name && (
                      <bdi className="block font-medium text-foreground">
                        {name}
                      </bdi>
                    )}
                    {tool.description}
                    {showAccess && (
                      <span className="block">
                        <ToolExposure agent={agent} tool={tool} mcp={mcp} />
                      </span>
                    )}
                  </p>
                )
              );
            })}
          </div>
        </div>
      </th>
      <DirectoryCell label={accountHeading}>{details}</DirectoryCell>
      {gateway && (
        <DirectoryCell label={gatewayHeading}>
          {tools.length === 1 ? (
            <ToolExposure agent={agent} tool={tools[0]} mcp={mcp} />
          ) : (
            tools.length > 1 && (
              <ul className="space-y-1 text-xs">
                {tools.map((tool) => (
                  <li
                    key={tool.name}
                    className="flex flex-wrap items-center gap-x-2 gap-y-0.5"
                  >
                    <ToolExposure agent={agent} tool={tool} mcp={mcp} />
                    <bdi>{tool.display_name}</bdi>
                  </li>
                ))}
              </ul>
            )
          )}
        </DirectoryCell>
      )}
      <DirectoryCell>
        {actions}
        {children}
      </DirectoryCell>
    </tr>
  );
}
