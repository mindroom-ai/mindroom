import { useEffect, useMemo, useRef, type ReactNode } from "react";
import {
  ArrowLeft,
  Bot,
  ChevronRight,
  ContactRound,
  KeyRound,
  LayoutGrid,
  Plug,
  UserRound,
  Wallet,
} from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { AgentsPanel, useAgentCatalog } from "./AgentsPanel";
import {
  ConnectionsHostContext,
  type ConnectionsView,
  type NavigateConnections,
  type OpenExternalLink,
} from "./connectionsHost";
import { useConnectionsConsent } from "./ConnectionsConsent";
import { ContactsPanel } from "./ContactsPanel";
import { EgressCredentialsPanel } from "./EgressCredentialsPanel";
import { ExternalApps } from "./ExternalApps";
import { safeExternalLink } from "./externalLink";
import { ModelAccountsPanel, useModelAccounts } from "./ModelAccountsPanel";
import { adaptConnectionsRequest, type ConnectionsRequest } from "./request";
import type { ConnectionsIdentity } from "./types";
import { useMcpSelection } from "./useMcpSelection";

export type { ConnectionsIdentity, ConnectionsView };

export interface ConnectionsWorkspaceProps {
  backendOrigin: string;
  request: ConnectionsRequest;
  identity: ConnectionsIdentity;
  view: ConnectionsView;
  navigate: NavigateConnections;
  agentName?: string;
  onBack: () => void;
  serverPicker?: ReactNode;
  onExternalLink?: OpenExternalLink;
}

const sections = {
  overview: {
    label: "Overview",
    description: "Your agents, accounts and access in one place.",
    icon: LayoutGrid,
  },
  agents: {
    label: "Agents & tools",
    description: "Manage the services and accounts your agents can use.",
    icon: Bot,
  },
  models: {
    label: "Model accounts",
    description: "Manage personal model sign-ins and check their usage.",
    icon: Wallet,
  },
  keys: {
    label: "Agent Keys",
    description: "Manage API keys, account reuse and request restrictions.",
    icon: KeyRound,
  },
  contacts: {
    label: "Contacts",
    description:
      "Review requests and decide what your contacts may ask your agents to do.",
    icon: ContactRound,
  },
  apps: {
    label: "External apps",
    description: "Control access to your agents’ tools from other apps.",
    icon: Plug,
  },
} as const;
const views = Object.keys(sections) as ConnectionsView[];

async function readAvatar(response: Response): Promise<Blob | null> {
  if (
    response.status !== 200 ||
    !/^image\/(png|jpeg|gif|webp|avif)$/i.test(
      response.headers.get("Content-Type") ?? "",
    )
  )
    return null;
  return response.blob();
}

/** The Chat host also keys this by the active client, not just its server and Matrix subject. */
export function ConnectionsWorkspace(props: ConnectionsWorkspaceProps) {
  return (
    <WorkspaceScope
      key={JSON.stringify([props.backendOrigin, props.identity.matrix_user_id])}
      {...props}
    />
  );
}

function WorkspaceScope({
  backendOrigin,
  request,
  identity,
  view,
  navigate,
  agentName,
  onBack,
  serverPicker,
  onExternalLink,
}: ConnectionsWorkspaceProps) {
  const send = useMemo(() => adaptConnectionsRequest(request), [request]);
  const loadAvatar = useMemo(
    () => (path: string, signal: AbortSignal) =>
      request(path, { method: "GET", signal }, readAvatar),
    [request],
  );
  const openExternalLink = useMemo<OpenExternalLink>(
    () => (event, url) => {
      const safe = safeExternalLink(url);
      if (safe) onExternalLink?.(event, safe);
      else event.preventDefault();
    },
    [onExternalLink],
  );
  const { connect, dialog } = useConnectionsConsent(send, openExternalLink);
  return (
    <ConnectionsHostContext
      value={{
        request: send,
        connect,
        embedded: {
          keysEnabled: identity.egress_enabled,
          navigate,
          loadAvatar,
          onExternalLink: openExternalLink,
        },
      }}
    >
      <WorkspaceLayout
        {...{
          backendOrigin,
          identity,
          view,
          navigate,
          agentName,
          onBack,
          serverPicker,
          send,
        }}
      />
      {dialog}
    </ConnectionsHostContext>
  );
}

function WorkspaceLayout({
  backendOrigin,
  identity,
  view,
  navigate,
  agentName,
  onBack,
  serverPicker,
  send,
}: Omit<ConnectionsWorkspaceProps, "request" | "onExternalLink"> & {
  send: ReturnType<typeof adaptConnectionsRequest>;
}) {
  const catalog = useAgentCatalog();
  const mcp = useMcpSelection();
  const models = useModelAccounts(send);
  const heading = useRef<HTMLHeadingElement>(null);
  const pane = useRef<HTMLElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const lastView = useRef(view);
  useEffect(() => {
    if (lastView.current === view) return;
    lastView.current = view;
    if (pane.current) pane.current.scrollTop = 0;
    if (frame.current) frame.current.scrollTop = 0;
    heading.current?.focus({ preventScroll: true });
  }, [view]);

  const allowed: Record<ConnectionsView, boolean> = {
    overview: true,
    agents: true,
    models: models.accounts.length > 0,
    keys: identity.egress_enabled,
    contacts: identity.contacts_enabled,
    apps: mcp.selection?.enabled === true,
  };
  const count = catalog.connections?.agents.length;
  const notes: Record<ConnectionsView, string> = {
    overview: "All connections",
    agents:
      count === undefined
        ? "Services and scopes"
        : `${count} ${count === 1 ? "agent" : "agents"}`,
    models: `${models.accounts.filter((account) => account.connected).length} of ${models.accounts.length} signed in`,
    keys: "Keys & restrictions",
    contacts: "Requests & access",
    apps: "Tool access & clients",
  };
  return (
    <div
      ref={frame}
      className="flex h-full min-h-0 w-full min-w-0 flex-col overflow-y-auto bg-background text-foreground lg:grid lg:grid-cols-[14rem_minmax(0,1fr)] lg:overflow-hidden"
    >
      <aside
        className={`${view === "overview" ? "order-2 block" : "hidden"} px-3 pb-6 sm:px-5 lg:order-none lg:block lg:min-h-0 lg:overflow-y-auto lg:border-e lg:bg-muted/30 lg:px-4 lg:py-5`}
      >
        <Button
          variant="ghost"
          className="mb-4 min-h-10 justify-start px-3 text-muted-foreground max-lg:hidden"
          onClick={onBack}
        >
          <ArrowLeft aria-hidden="true" className="size-4 rtl:rotate-180" />{" "}
          Back to chat
        </Button>
        <p className="mb-3 px-3 text-xl font-semibold tracking-tight max-lg:hidden">
          Connections
        </p>
        <nav
          aria-label="Connections sections"
          className="overflow-hidden rounded-2xl border bg-card lg:space-y-1 lg:overflow-visible lg:rounded-none lg:border-0 lg:bg-transparent"
        >
          {views
            .filter((item) => allowed[item])
            .map((item) => {
              const { icon: Icon, label } = sections[item];
              return (
                <Button
                  key={item}
                  variant="ghost"
                  aria-current={view === item ? "page" : undefined}
                  onClick={() => navigate(item)}
                  className={`h-auto min-h-14 w-full justify-start gap-3 rounded-none px-3 py-2.5 text-start hover:bg-muted/60 aria-[current=page]:bg-primary/10 aria-[current=page]:text-primary max-lg:not-last:border-b lg:min-h-12 lg:rounded-xl ${item === "overview" ? "max-lg:hidden" : ""}`}
                >
                  <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-muted text-primary">
                    <Icon className="size-4" aria-hidden="true" />
                  </span>
                  <span className="min-w-0 flex-1 whitespace-normal">
                    <span className="block font-semibold">{label}</span>
                    <span className="block text-xs font-normal text-muted-foreground">
                      {notes[item]}
                    </span>
                  </span>
                  <ChevronRight
                    className="size-4 shrink-0 text-muted-foreground lg:hidden rtl:rotate-180"
                    aria-hidden="true"
                  />
                </Button>
              );
            })}
        </nav>
      </aside>
      <main
        ref={pane}
        className="min-w-0 px-3 py-4 sm:px-5 lg:min-h-0 lg:overflow-y-auto lg:px-7 lg:py-6"
      >
        <div className="mx-auto max-w-6xl space-y-5">
          <Button
            variant="ghost"
            className="min-h-10 justify-start px-2 text-muted-foreground lg:hidden"
            onClick={view === "overview" ? onBack : () => navigate("overview")}
          >
            <ArrowLeft className="size-4 rtl:rotate-180" aria-hidden="true" />{" "}
            {view === "overview" ? "Back to chat" : "Back to Connections"}
          </Button>
          <header className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border bg-card px-3 py-2.5 sm:px-4">
            <div className="flex min-w-0 items-center gap-3">
              <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-primary/10 text-primary">
                <UserRound className="size-4" aria-hidden="true" />
              </span>
              <div className="min-w-0 wrap-anywhere">
                <p className="text-xs text-muted-foreground">Signed in as</p>
                <p
                  className="text-sm font-semibold"
                  title={identity.matrix_user_id}
                >
                  <bdi>{identity.display_name}</bdi>
                </p>
              </div>
            </div>
            <div className="min-w-0 max-w-full wrap-anywhere text-sm text-muted-foreground">
              {serverPicker ?? <bdi>{backendOrigin}</bdi>}
            </div>
          </header>
          <div className="space-y-1">
            <h1
              ref={heading}
              tabIndex={-1}
              className="text-2xl font-semibold tracking-tight focus:outline-none sm:text-3xl"
            >
              {view === "overview" ? "Connections" : sections[view].label}
            </h1>
            <p className="max-w-2xl text-sm text-muted-foreground">
              {sections[view].description}
            </p>
          </div>
          {view === "overview" && (
            <>
              {(models.loading || mcp.loading) && (
                <p role="status" className="text-sm text-muted-foreground">
                  Checking available sections…
                </p>
              )}
              {models.error && (
                <Button variant="outline" onClick={models.reload}>
                  Retry model accounts
                </Button>
              )}
              {mcp.error && (
                <Button variant="outline" onClick={() => void mcp.reload()}>
                  Retry external app access
                </Button>
              )}
              <p className="hidden rounded-2xl border bg-card p-5 text-sm text-muted-foreground lg:block">
                Choose a section to see what’s connected and manage what this
                server can access.
              </p>
            </>
          )}
          {view === "agents" && (
            <AgentsPanel agentName={agentName} catalog={catalog} mcp={mcp} />
          )}
          {view === "models" && (
            <ModelAccountsPanel state={models} send={send} />
          )}
          {view === "apps" && (
            <ExternalApps origin={backendOrigin} mcp={mcp} catalog={catalog} />
          )}
          {view === "keys" && allowed.keys && (
            <EgressCredentialsPanel key={agentName} agentName={agentName} />
          )}
          {view === "contacts" && allowed.contacts && (
            <ContactsPanel agentName={agentName} />
          )}
          {((view === "keys" && !allowed.keys) ||
            (view === "contacts" && !allowed.contacts)) && (
            <Alert>
              <AlertDescription>
                This section is not available for your account on this server.
              </AlertDescription>
            </Alert>
          )}
        </div>
      </main>
    </div>
  );
}
