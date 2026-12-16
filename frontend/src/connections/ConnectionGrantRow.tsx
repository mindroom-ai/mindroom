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
  serviceAccount,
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
  serviceAccount: boolean | undefined;
  tools: ConnectionTool[];
  mcp: McpSelectionState;
  details: ReactNode;
  actions: ReactNode;
  children: ReactNode;
}) {
  const accountKind =
    serviceAccount === undefined
      ? null
      : serviceAccount
        ? "Server service account"
        : service.is_shared
          ? "Shared account"
          : "Personal account";
  return (
    <div className="grid min-w-0 grid-cols-2 gap-x-4 gap-y-2.5 border-t border-border/60 px-3 py-3 text-sm @md:px-4 @2xl:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)_minmax(0,1fr)] @2xl:items-start">
      <div className="col-span-full flex min-w-0 items-start gap-3 @2xl:col-span-1">
        {byService ? (
          <AgentAvatar agent={agent} />
        ) : (
          <ConnectionIcon
            names={[service.provider, service.display_name]}
            iconName={service.icon}
            className="size-8 rounded-lg [&_svg]:size-4"
          />
        )}
        <div className="min-w-0 space-y-0.5 wrap-anywhere">
          <p className="font-medium">
            {byService ? agentLabel : service.display_name}
          </p>
          {accountKind && (
            <p className="text-xs text-muted-foreground">{accountKind}</p>
          )}
          {tools.map((tool) => {
            const name =
              tool.display_name !== service.display_name && tool.display_name;
            const showAccess =
              !mcp.selection?.enabled &&
              (!agent.can_use || !agent.mcp_available || !tool.mcp_available);
            return (
              (name || tool.description || showAccess) && (
                <p key={tool.name} className="text-xs text-muted-foreground">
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
        </div>
      </div>
      {details}
      <div className="min-w-0 wrap-anywhere">{actions}</div>
      {mcp.selection?.enabled && tools.length > 0 && (
        <details className="col-span-full min-w-0 text-xs wrap-anywhere text-muted-foreground">
          <summary className="w-fit cursor-pointer rounded py-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
            MCP tool access
          </summary>
          <ul className="pt-1">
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
      {children}
    </div>
  );
}
