import { AgentsPanel, useAgentCatalog } from "./AgentsPanel";
import { ConnectedClients } from "./ConnectedClients";
import { ConnectionsHeader } from "./ConnectionsHeader";
import { McpSelectionFeedback, McpSetup } from "./ExternalApps";
import { ModelAccounts } from "./ModelAccounts";
import { StandaloneConnectionsHost } from "./StandaloneConnectionsHost";
import { useMcpSelection } from "./useMcpSelection";

function PortalSections() {
  const catalog = useAgentCatalog();
  const mcp = useMcpSelection();
  return (
    <>
      <McpSelectionFeedback mcp={mcp} intro />
      <AgentsPanel catalog={catalog} mcp={mcp} />
      <ModelAccounts />
      <ConnectedClients />
      {mcp.selection?.enabled && <McpSetup origin={window.location.origin} />}
    </>
  );
}

export function Connections() {
  return (
    <main className="min-h-screen bg-muted/20 px-4 py-8 sm:px-6 sm:py-12">
      <div className="mx-auto max-w-6xl space-y-6">
        <ConnectionsHeader current="agents" title="Your MindRoom connections">
          See each agent’s tools and connect the accounts they need.
        </ConnectionsHeader>
        <StandaloneConnectionsHost>
          <PortalSections />
        </StandaloneConnectionsHost>
      </div>
    </main>
  );
}
