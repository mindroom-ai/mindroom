import { ConnectionsHeader } from "./ConnectionsHeader";
import { EgressCredentialsPanel } from "./EgressCredentialsPanel";
import { StandaloneConnectionsHost } from "./StandaloneConnectionsHost";

/** The agent the page was opened for, from a `#egress-agent-<name>` link such as Manage services on the Agents tab. */
function linkedAgent(): string | null {
  const prefix = "#egress-agent-";
  const { hash } = window.location;
  // Agent names are letters, digits, and underscores, so nothing in them is escaped.
  return hash.startsWith(prefix) ? hash.slice(prefix.length) : null;
}

export function EgressCredentials() {
  return (
    <main className="min-h-screen bg-muted/20 px-4 py-8 sm:px-6 sm:py-12">
      <div className="mx-auto max-w-6xl space-y-6">
        <ConnectionsHeader
          current="keys"
          title="Agent Keys"
          howItWorks="Connect an account or paste an API key for the services below, or add a service of your own. MindRoom stores them and adds them to your agents' requests to the matching websites. Your agents never get the keys themselves, but a website can send a key back in its response (an echo service does), so only add keys for sites you trust. Saved keys cannot be read back."
        >
          Connect accounts or add API keys; MindRoom adds them to your agents'
          requests and your agents never get the keys themselves.
        </ConnectionsHeader>
        <StandaloneConnectionsHost>
          <EgressCredentialsPanel agentName={linkedAgent() ?? undefined} />
        </StandaloneConnectionsHost>
      </div>
    </main>
  );
}
