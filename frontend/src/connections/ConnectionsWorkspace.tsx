import {
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  ArrowLeft,
  Bot,
  ChevronRight,
  ContactRound,
  KeyRound,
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
  browserAction?: ReactNode;
  onExternalLink?: OpenExternalLink;
}

const sections = {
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
type Section = keyof typeof sections;
const views = Object.keys(sections) as Section[];
const caption = "Manage your agents, accounts and access.";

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
  request,
  onExternalLink,
  ...layoutProps
}: ConnectionsWorkspaceProps) {
  const { identity, navigate } = layoutProps;
  const send = useMemo(() => adaptConnectionsRequest(request), [request]);
  const loadAvatar = useMemo(
    () => (path: string, signal: AbortSignal) =>
      request(path, { method: "GET", signal }, readAvatar),
    [request],
  );
  const { connect, dialog } = useConnectionsConsent(send, onExternalLink);
  return (
    <ConnectionsHostContext
      value={{
        request: send,
        connect,
        embedded: {
          keysEnabled: identity.egress_enabled,
          navigate,
          loadAvatar,
          onExternalLink,
        },
      }}
    >
      <WorkspaceLayout {...layoutProps} />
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
  browserAction,
}: Omit<ConnectionsWorkspaceProps, "request" | "onExternalLink">) {
  const heading = useRef<HTMLHeadingElement>(null);
  const header = useRef<HTMLElement>(null);
  const pane = useRef<HTMLElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(false);
  useLayoutEffect(() => {
    const element = frame.current;
    if (!element) return;
    const measure = () => {
      const rem =
        parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
      setWide(element.clientWidth >= 62 * rem);
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    // Page zoom in Chat changes the root font size, not necessarily the frame width.
    if (header.current) observer.observe(header.current);
    return () => observer.disconnect();
  }, []);

  // Once the desktop default opens, keep it until Back or route navigation closes it.
  const [overviewDetail, setOverviewDetail] = useState(false);
  const showDefault = view === "overview" && (wide || overviewDetail);
  if (showDefault !== overviewDetail) setOverviewDetail(showDefault);
  const active = view === "overview" ? (showDefault ? "agents" : null) : view;
  const mcp = useMcpSelection();
  const models = useModelAccounts();
  const catalog = useAgentCatalog(
    active === "agents" ||
      (active === "apps" && mcp.selection?.enabled === true),
  );
  const scopedAgentName = view === "agents" ? agentName : undefined;
  const lastPage = useRef({ view, active, scopedAgentName });
  // Reset before panels scroll to an explicit link target, not on resize.
  useLayoutEffect(() => {
    const previous = lastPage.current;
    lastPage.current = { view, active, scopedAgentName };
    if (
      previous.view === view &&
      previous.scopedAgentName === scopedAgentName &&
      (active !== null || previous.active === null)
    )
      return;
    if (pane.current) pane.current.scrollTop = 0;
    heading.current?.focus({ preventScroll: true });
  }, [view, active, scopedAgentName]);

  const allowed: Record<Section, boolean> = {
    agents: true,
    models: models.accounts.length > 0,
    keys: identity.egress_enabled,
    contacts: identity.contacts_enabled,
    apps: mcp.selection?.enabled === true,
  };
  const count = catalog.connections?.agents.length;
  const notes: Record<Section, string> = {
    agents:
      count === undefined
        ? "Services and scopes"
        : `${count} ${count === 1 ? "agent" : "agents"}`,
    models: `${models.accounts.filter((account) => account.connected).length} of ${models.accounts.length} signed in`,
    keys: "Keys & restrictions",
    contacts: "Requests & access",
    apps: "Tool access & clients",
  };
  const backToChat = wide || !active;
  const goBack = () => {
    if (backToChat) onBack();
    else if (view === "overview") setOverviewDetail(false);
    else navigate("overview");
  };
  const back = (
    <Button
      variant="ghost"
      className="min-h-11 justify-start gap-2 px-2 text-muted-foreground"
      onClick={goBack}
    >
      <ArrowLeft aria-hidden="true" className="size-4 rtl:rotate-180" />
      {backToChat ? "Back to chat" : "Back to Connections"}
    </Button>
  );
  const navigation = (
    <>
      <nav
        aria-label="Connections sections"
        className={wide ? "space-y-1" : "divide-y rounded-2xl border bg-card"}
      >
        {views
          .filter((item) => allowed[item])
          .map((item) => {
            const { icon: Icon, label } = sections[item];
            return (
              <Button
                key={item}
                variant="ghost"
                aria-current={active === item ? "page" : undefined}
                onClick={() => {
                  if (active !== item || agentName) navigate(item);
                }}
                className={`h-auto w-full justify-start gap-2.5 whitespace-normal text-start aria-[current=page]:bg-primary/10 aria-[current=page]:text-primary ${wide ? "min-h-10 rounded-lg px-2.5 py-1.5" : "min-h-14 rounded-none px-3 py-2.5 first:rounded-t-2xl last:rounded-b-2xl"}`}
              >
                <span
                  className={`grid shrink-0 place-items-center rounded-lg ${wide ? "size-7 bg-muted/80" : "size-9 bg-primary/10 text-primary"}`}
                >
                  <Icon className="size-4" aria-hidden="true" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block font-semibold">{label}</span>
                  {!wide && (
                    <span className="block text-xs font-normal text-muted-foreground">
                      {notes[item]}
                    </span>
                  )}
                </span>
                {!wide && (
                  <ChevronRight
                    className="size-4 shrink-0 text-muted-foreground rtl:rotate-180"
                    aria-hidden="true"
                  />
                )}
              </Button>
            );
          })}
      </nav>
      {browserAction && <div className="mt-3">{browserAction}</div>}
      {!wide && (models.loading || mcp.loading) && (
        <p role="status" className="mt-3 text-sm text-muted-foreground">
          Checking available sections…
        </p>
      )}
      {models.error && active !== "models" && (
        <Button
          variant="outline"
          size="sm"
          className="mt-3 h-auto min-h-9 whitespace-normal"
          onClick={models.reload}
        >
          Retry model accounts
        </Button>
      )}
      {mcp.error && active !== "apps" && (
        <Button
          variant="outline"
          size="sm"
          className="mt-3 h-auto min-h-9 whitespace-normal"
          onClick={() => void mcp.reload()}
        >
          Retry external app access
        </Button>
      )}
    </>
  );
  const [initial] = identity.display_name.trim();
  const section = active && sections[active];
  return (
    <div
      ref={frame}
      className={`h-full min-h-0 w-full min-w-0 overflow-hidden bg-background text-foreground ${wide ? "grid grid-cols-[12.5rem_minmax(0,1fr)]" : "flex flex-col"}`}
    >
      {wide && (
        <aside className="min-h-0 overflow-y-auto border-e bg-linear-to-b from-muted/70 to-muted/30 px-3 py-5">
          {back}
          <p className="mt-3 mb-2 px-2.5 text-base font-semibold tracking-tight">
            Connections
          </p>
          {navigation}
        </aside>
      )}
      <section
        ref={pane}
        aria-label="Connections"
        className="min-h-0 min-w-0 overflow-y-auto"
      >
        <div
          className={`mx-auto max-w-6xl space-y-4 ${wide ? "px-7 py-6" : "px-4 pt-2 pb-6 sm:px-6"}`}
        >
          {!wide && back}
          <header ref={header} className="space-y-1">
            <h1
              ref={wide ? undefined : heading}
              tabIndex={wide ? undefined : -1}
              className="text-3xl font-semibold tracking-tight focus:outline-none"
            >
              {wide || !section ? "Connections" : section.label}
            </h1>
            <p className="text-sm text-muted-foreground">
              {wide || !section ? caption : section.description}
            </p>
          </header>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border bg-card px-3 py-2.5">
            <div className="flex min-w-0 items-center gap-2.5">
              <span
                aria-hidden="true"
                className="grid size-9 shrink-0 place-items-center rounded-lg bg-primary/10 text-sm font-semibold text-primary"
              >
                {initial ? (
                  <bdi>{initial.toUpperCase()}</bdi>
                ) : (
                  <UserRound className="size-4" />
                )}
              </span>
              <div className="min-w-0 wrap-anywhere">
                <p className="text-sm font-semibold">
                  <span className="text-xs font-normal text-muted-foreground">
                    Signed in as
                  </span>{" "}
                  <bdi>{identity.display_name}</bdi>
                </p>
                <bdi className="block text-xs text-muted-foreground">
                  {identity.matrix_user_id}
                </bdi>
              </div>
            </div>
            <div className="ms-auto min-w-0 max-w-full wrap-anywhere text-sm text-muted-foreground [&>*]:max-w-full">
              {serverPicker ?? <bdi>{backendOrigin}</bdi>}
            </div>
            {!wide && active && browserAction}
          </div>
          {!active && navigation}
          {wide && section && (
            <div className="space-y-1 pt-1">
              <h2
                ref={heading}
                tabIndex={-1}
                className="text-xl font-semibold tracking-tight focus:outline-none"
              >
                {section.label}
              </h2>
              <p className="text-sm text-muted-foreground">
                {section.description}
              </p>
            </div>
          )}
          {active === "agents" && (
            <AgentsPanel
              agentName={scopedAgentName}
              catalog={catalog}
              mcp={mcp}
            />
          )}
          {active === "models" && <ModelAccountsPanel state={models} />}
          {active === "apps" && (
            <ExternalApps origin={backendOrigin} mcp={mcp} catalog={catalog} />
          )}
          {active === "keys" && allowed.keys && (
            <EgressCredentialsPanel key={agentName} agentName={agentName} />
          )}
          {active === "contacts" && allowed.contacts && (
            <ContactsPanel agentName={agentName} />
          )}
          {((active === "keys" && !allowed.keys) ||
            (active === "contacts" && !allowed.contacts)) && (
            <Alert>
              <AlertDescription>
                This section is not available for your account on this server.
              </AlertDescription>
            </Alert>
          )}
        </div>
      </section>
    </div>
  );
}
