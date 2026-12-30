import { ChevronDown } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { AgentCatalogFeedback, type useAgentCatalog } from "./AgentsPanel";
import { ConnectedClients } from "./ConnectedClients";
import { directoryLabel } from "./ConnectionDirectory";
import { McpAgentChoice, ToolExposure, ToolName } from "./ToolRow";
import type { McpSelectionState } from "./useMcpSelection";

export function McpSelectionFeedback({ mcp }: { mcp: McpSelectionState }) {
  return (
    <>
      {mcp.loading && (
        <p role="status" className="text-sm text-muted-foreground">
          Loading MCP selection…
        </p>
      )}
      {mcp.selection?.unavailable_reason === "account_required" && (
        <Alert>
          <AlertDescription>
            MCP access isn't enabled for your account. You can still manage your
            MindRoom connections. Ask an administrator to enable access from
            external apps.
          </AlertDescription>
        </Alert>
      )}
      {mcp.error && (
        <Alert variant="destructive">
          <AlertDescription>{mcp.error}</AlertDescription>
          <Button
            variant="outline"
            size="sm"
            className="mt-3"
            disabled={mcp.loading || mcp.saving}
            onClick={() => void mcp.reload()}
          >
            Reload selection
          </Button>
        </Alert>
      )}
    </>
  );
}

function McpSetup({ origin }: { origin: string }) {
  const gatewayUrl = "'" + origin.replace(/'/g, "'\\''") + "/mcp'";
  return (
    <section
      aria-label="MindRoom MCP gateway"
      className="space-y-3 border-t pt-5 text-xs text-muted-foreground"
    >
      <div className="space-y-1">
        <h2 className="text-sm font-medium text-foreground">
          MindRoom MCP gateway
        </h2>
        <p>
          Use your selected agent tools outside MindRoom, in Claude Code, Codex,
          or another MCP client. Your selection applies to every connected MCP
          client for your account.
        </p>
      </div>
      {[
        [
          "Claude Code",
          `claude mcp add --transport http --scope user mindroom ${gatewayUrl}`,
        ],
        ["Codex", `codex mcp add mindroom --url ${gatewayUrl}`],
      ].map(([name, command]) => (
        <div
          key={name}
          className="grid gap-1.5 sm:grid-cols-[6rem_minmax(0,1fr)] sm:items-center sm:gap-3"
        >
          <span className="font-medium">{name}</span>
          <code className="block min-w-0 select-text wrap-anywhere whitespace-pre-wrap rounded-md bg-muted/60 px-3 py-2 text-foreground">
            {command}
          </code>
        </div>
      ))}
      <p>
        Run a command in your terminal, then sign in using <code>/mcp</code> in
        Claude Code or <code>codex mcp login mindroom</code> in Codex.
      </p>
    </section>
  );
}

export function ExternalApps({
  origin,
  mcp,
  catalog,
}: {
  origin: string;
  mcp: McpSelectionState;
  catalog: ReturnType<typeof useAgentCatalog>;
}) {
  const allAgents = catalog.connections?.agents;
  const labels = allAgents?.map((agent) => agent.agent_display_name) ?? [];
  const agents = allAgents
    ?.filter((agent) => agent.can_use && agent.mcp_available)
    .map((agent) => ({
      agent,
      label: directoryLabel(agent.agent_display_name, agent.agent_name, labels),
    }));
  return (
    <>
      <McpSelectionFeedback mcp={mcp} />
      {mcp.selection?.enabled ? (
        <>
          <div className="rounded-2xl border bg-card p-4 sm:p-5">
            <McpSetup origin={origin} />
          </div>
          <section className="space-y-3" aria-label="Tool access">
            <div className="space-y-1">
              <h2 className="text-lg font-semibold">Tool access</h2>
              <p className="text-sm text-muted-foreground">
                Choose which tools apps can use. This does not change what your
                agents can use inside MindRoom.
              </p>
            </div>
            <AgentCatalogFeedback catalog={catalog} />
            {agents?.length === 0 && (
              <p className="text-sm text-muted-foreground">
                No agents are available through this gateway.
              </p>
            )}
            {agents?.map(({ agent, label }) => (
              <details
                key={agent.agent_name}
                className="group rounded-2xl border bg-card"
              >
                <summary className="flex min-h-12 cursor-pointer list-none items-center justify-between gap-3 rounded-2xl px-4 py-3 text-sm font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                  {label}
                  <ChevronDown
                    className="size-4 shrink-0 text-muted-foreground group-open:rotate-180"
                    aria-hidden="true"
                  />
                </summary>
                <div className="border-t px-4 py-3">
                  <McpAgentChoice agent={agent} agentLabel={label} mcp={mcp} />
                </div>
                <ul className="divide-y border-t">
                  {agent.tools
                    .filter((tool) => tool.mcp_available)
                    .map((tool) => (
                      <li
                        key={tool.name}
                        className="flex min-h-12 items-center justify-between gap-3 px-4 py-2"
                      >
                        <ToolName tool={tool} />
                        <ToolExposure
                          tool={tool}
                          agent={agent}
                          agentLabel={label}
                          mcp={mcp}
                        />
                      </li>
                    ))}
                </ul>
              </details>
            ))}
          </section>
          <ConnectedClients />
        </>
      ) : !mcp.loading && !mcp.error && !mcp.selection?.unavailable_reason ? (
        <Alert>
          <AlertDescription>
            External apps are not enabled on this server.
          </AlertDescription>
        </Alert>
      ) : null}
    </>
  );
}
