import type { ReactNode } from "react";
import { AgentAvatar } from "./AgentAvatar";
import { ConnectionIcon } from "./ConnectionIcon";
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
  return (
    <div className="grid min-w-0 gap-3 border-t border-border/75 px-4 py-4 text-sm @md:px-5 @xl:grid-cols-[minmax(0,1fr)_auto] @xl:items-start">
      <div className="flex min-w-0 items-start gap-2.5">
        {byService ? (
          <AgentAvatar
            agent={agent}
            className="size-8 rounded-full border-0 outline-none"
          />
        ) : (
          <ConnectionIcon
            names={[service.provider, service.display_name]}
            iconName={service.icon}
            className="size-8 bg-transparent ring-0 [&_svg]:size-[1.125rem]"
          />
        )}
        <div className="min-w-0 space-y-1.5 wrap-anywhere">
          <bdi className="block text-[0.9375rem] leading-tight font-semibold">
            {byService ? agentLabel : service.display_name}
          </bdi>
          {details}
          {tools.map((tool) => {
            const name =
              tool.display_name !== service.display_name && tool.display_name;
            const showAccess =
              !mcp.selection?.enabled &&
              (!agent.can_use || !agent.mcp_available || !tool.mcp_available);
            return (
              (name || tool.description || showAccess) && (
                <p
                  key={tool.name}
                  className="text-[0.8125rem] text-muted-foreground"
                >
                  {name && (
                    <span className="block font-medium text-foreground">
                      {name}
                    </span>
                  )}
                  {tool.description}
                  {showAccess && (
                    <ToolExposure agent={agent} tool={tool} mcp={mcp} />
                  )}
                </p>
              )
            );
          })}
          {mcp.selection?.enabled && tools.length > 0 && (
            <details className="text-[0.8125rem] text-muted-foreground">
              <summary className="min-h-11 w-fit cursor-pointer content-center rounded-md font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring @md:pointer-fine:min-h-7">
                MCP tool access
              </summary>
              <ul>
                {tools.map((tool) => (
                  <li
                    key={tool.name}
                    className="flex min-h-8 flex-wrap items-center gap-2"
                  >
                    <span>{tool.display_name}</span>
                    <ToolExposure agent={agent} tool={tool} mcp={mcp} />
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      </div>
      {actions && (
        <div className="min-w-0 wrap-anywhere @xl:justify-self-end">
          {actions}
        </div>
      )}
      {children}
    </div>
  );
}
