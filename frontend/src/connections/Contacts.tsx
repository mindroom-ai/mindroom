import { ConnectionsHeader } from "./ConnectionsHeader";
import { ContactsPanel } from "./ContactsPanel";
import { StandaloneConnectionsHost } from "./StandaloneConnectionsHost";

export function Contacts() {
  return (
    <main className="min-h-screen bg-muted/20 px-4 py-8 sm:px-6 sm:py-12">
      <div className="mx-auto max-w-6xl space-y-6">
        <ConnectionsHeader
          current="contacts"
          title="Your contacts"
          howItWorks="A contact lets the other side start turns of your agent that run with your authority, limited to the tools you choose for that contact. Anything those tools can reach, the other side can ask for. Rules and the judge reduce accidental sharing, but they are not a security boundary."
        >
          See who your agents are in touch with, and the rules and tools they
          use there.
        </ConnectionsHeader>
        <StandaloneConnectionsHost>
          <ContactsPanel />
        </StandaloneConnectionsHost>
      </div>
    </main>
  );
}
