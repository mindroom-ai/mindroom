import { useLayoutEffect, useMemo, useRef, type ReactNode } from "react";
import {
  ArrowLeft,
  Bot,
  ChevronDown,
  ContactRound,
  KeyRound,
  Plug,
  UserRound,
  Wallet,
} from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";
import { AgentsPanel, useAgentCatalog } from "./AgentsPanel";
import {
  ConnectionsHostContext,
  type ConnectionsView,
  type NavigateConnections,
  type OpenExternalLink,
} from "./connectionsHost";
import { ConnectionsLink } from "./ConnectionsLink";
import { useConnectionsConsent } from "./ConnectionsConsent";
import { ContactsPanel } from "./ContactsPanel";
import { EgressCredentialsPanel } from "./EgressCredentialsPanel";
import { ExternalApps, McpSelectionFeedback } from "./ExternalApps";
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
const sectionPickerLabel = "Connections sections";

type WorkspaceScopeProps = ConnectionsWorkspaceProps & {
  preferenceScope: string;
};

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
  const preferenceScope = JSON.stringify([
    props.backendOrigin,
    props.identity.matrix_user_id,
  ]);
  return (
    <WorkspaceScope
      key={preferenceScope}
      {...props}
      preferenceScope={preferenceScope}
    />
  );
}

function WorkspaceScope({
  request,
  onExternalLink,
  ...layoutProps
}: WorkspaceScopeProps) {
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
        authFlow: "return-code",
        loadAvatar,
        onExternalLink,
        navigation: { keysEnabled: identity.egress_enabled, navigate },
      }}
    >
      <WorkspaceLayout {...layoutProps} dialog={dialog} />
    </ConnectionsHostContext>
  );
}

export function WorkspaceLayout({
  backendOrigin,
  identity,
  view,
  navigate,
  agentName,
  onBack,
  serverPicker,
  browserAction,
  preferenceScope,
  dialog,
  notice,
}: Omit<WorkspaceScopeProps, "request" | "onExternalLink" | "onBack"> & {
  onBack?: () => void;
  dialog?: ReactNode;
  notice?: ReactNode;
}) {
  const heading = useRef<HTMLHeadingElement>(null);
  const pickerNavigated = useRef(false);
  const pane = useRef<HTMLElement>(null);
  const active = view === "overview" ? "agents" : view;
  const mcp = useMcpSelection();
  const models = useModelAccounts();
  const catalog = useAgentCatalog(
    active === "agents" ||
      (active === "apps" && mcp.selection?.enabled === true),
  );
  const scopedAgentName = view === "agents" ? agentName : undefined;
  const lastPage = useRef({ active, scopedAgentName });
  // Reset before panels scroll to an explicit link target, not on resize.
  useLayoutEffect(() => {
    const previous = lastPage.current;
    lastPage.current = { active, scopedAgentName };
    if (
      previous.active === active &&
      previous.scopedAgentName === scopedAgentName
    )
      return;
    if (pane.current) pane.current.scrollTop = 0;
    heading.current?.focus({ preventScroll: true });
  }, [active, scopedAgentName]);

  const allowed: Record<Section, boolean> = {
    agents: true,
    models: models.accounts.length > 0,
    keys: identity.egress_enabled,
    contacts: identity.contacts_enabled,
    apps:
      mcp.selection?.enabled === true ||
      mcp.selection?.unavailable_reason === "account_required",
  };
  // Keep a direct link represented in the picker even when its section is unavailable.
  // A failed check also keeps the section reachable so its own error and Retry can be used.
  const visible = views.filter(
    (item) =>
      item === active ||
      allowed[item] ||
      (item === "models" && models.error) ||
      (item === "apps" && mcp.error),
  );
  const pickSection = (next: Section) => {
    if (next === active && !agentName) return false;
    navigate(next === "agents" ? "overview" : next);
    return true;
  };
  const backToOverview = active !== "agents" || Boolean(scopedAgentName);
  const [initial] = identity.display_name.trim();
  const section = sections[active];
  const SectionIcon = section.icon;
  const direction =
    globalThis.document?.documentElement.dir === "rtl" ? "rtl" : "ltr";
  return (
    <div className="@container/connections-workspace h-full min-h-0 min-w-0 bg-background text-foreground">
      <div className="grid h-full min-h-0 grid-rows-[fit-content(50%)_minmax(0,1fr)]">
        <div className="min-h-0 min-w-0 overflow-auto border-b bg-card">
          <div className="flex min-w-0 flex-col gap-x-4 gap-y-1.5 px-3 py-1.5 connections-wide:flex-row connections-wide:items-center connections-wide:px-5 connections-wide:py-2">
            <div className="flex min-w-0 items-center gap-2">
              {onBack && (
                <Button
                  variant="ghost"
                  className={`min-h-11 gap-2 px-2.5 text-muted-foreground ${backToOverview ? "hidden connections-wide:inline-flex" : ""}`}
                  onClick={onBack}
                >
                  <ArrowLeft
                    aria-hidden="true"
                    className="size-4 shrink-0 rtl:rotate-180"
                  />
                  Back to chat
                </Button>
              )}
              {backToOverview && (
                <Button
                  variant="ghost"
                  aria-label="Back to Connections"
                  className="min-h-11 gap-2 px-2.5 text-muted-foreground connections-wide:hidden"
                  onClick={() => navigate("overview")}
                >
                  <ArrowLeft
                    aria-hidden="true"
                    className="size-4 shrink-0 rtl:rotate-180"
                  />
                  Back
                </Button>
              )}
              <DropdownMenu dir={direction} modal={false}>
                <DropdownMenuTrigger asChild>
                  <Button
                    variant="outline"
                    aria-label={sectionPickerLabel}
                    aria-description={section.label}
                    className="h-auto min-h-11 min-w-0 flex-1 justify-start gap-2 px-2.5 text-start font-semibold whitespace-normal data-[state=open]:bg-primary/10 connections-wide:hidden"
                  >
                    <SectionIcon
                      aria-hidden="true"
                      className="size-4 shrink-0 text-primary"
                    />
                    <span className="min-w-0 wrap-anywhere">
                      {section.label}
                    </span>
                    <ChevronDown
                      aria-hidden="true"
                      className="ms-auto size-4 shrink-0 text-muted-foreground"
                    />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent
                  align="end"
                  collisionPadding={8}
                  hideWhenDetached
                  className="max-h-(--radix-dropdown-menu-content-available-height) min-w-[min(12rem,var(--radix-dropdown-menu-content-available-width))] max-w-(--radix-dropdown-menu-content-available-width) overflow-y-auto overscroll-contain"
                  onCloseAutoFocus={(event) => {
                    if (!pickerNavigated.current) return;
                    pickerNavigated.current = false;
                    event.preventDefault();
                    heading.current?.focus({ preventScroll: true });
                  }}
                >
                  <DropdownMenuRadioGroup value={active}>
                    {visible.map((item) => (
                      <DropdownMenuRadioItem
                        key={item}
                        value={item}
                        onSelect={() => {
                          pickerNavigated.current = pickSection(item);
                        }}
                        className="min-h-11 rounded-md pe-3 font-medium wrap-anywhere data-[state=checked]:bg-primary/10 data-[state=checked]:text-primary rtl:pr-8 rtl:pl-3 rtl:[&>span:first-child]:right-2 rtl:[&>span:first-child]:left-auto"
                      >
                        {sections[item].label}
                      </DropdownMenuRadioItem>
                    ))}
                  </DropdownMenuRadioGroup>
                </DropdownMenuContent>
              </DropdownMenu>
            </div>
            <div className="connections-toolbar-details flex min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-2">
              <div className="flex min-w-0 grow basis-36 flex-col gap-0.5 connections-wide:contents">
                <div className="flex min-w-0 grow items-center gap-2">
                  <span
                    aria-hidden="true"
                    className="hidden size-8 shrink-0 place-items-center rounded-lg bg-primary/10 text-xs font-semibold text-primary connections-wide:grid"
                  >
                    {initial ? (
                      <bdi>{initial.toUpperCase()}</bdi>
                    ) : (
                      <UserRound className="size-4" />
                    )}
                  </span>
                  <div className="min-w-0 wrap-anywhere">
                    <p className="text-xs font-semibold connections-wide:text-sm">
                      <span className="sr-only">Signed in as </span>
                      <bdi>{identity.display_name}</bdi>
                    </p>
                    <bdi className="block text-xs text-muted-foreground">
                      {identity.matrix_user_id}
                    </bdi>
                  </div>
                </div>
                <div className="connections-toolbar-server min-w-0 max-w-full wrap-anywhere text-xs text-muted-foreground connections-wide:text-sm [&>*]:max-w-full">
                  {serverPicker ?? <bdi>{backendOrigin}</bdi>}
                </div>
              </div>
              {browserAction}
            </div>
          </div>
          {notice}
          <div className="connections-pending-sign-in contents">{dialog}</div>
        </div>
        <div className="grid min-h-0 min-w-0 grid-cols-[minmax(0,1fr)] connections-wide:grid-cols-[12.5rem_minmax(0,1fr)]">
          <nav
            aria-label={sectionPickerLabel}
            className="hidden min-h-0 space-y-1 overflow-y-auto border-e bg-linear-to-b from-muted/70 to-muted/30 px-3 py-4 connections-wide:block"
          >
            {visible.map((item) => {
              const { icon: Icon, label } = sections[item];
              return (
                <ConnectionsLink
                  key={item}
                  view={item === "agents" ? "overview" : item}
                  aria-current={active === item ? "page" : undefined}
                  onNavigate={() => pickSection(item)}
                  className={cn(
                    buttonVariants({ variant: "ghost" }),
                    "h-auto min-h-11 w-full justify-start gap-2.5 rounded-lg px-2.5 py-1.5 text-start font-semibold whitespace-normal aria-[current=page]:bg-primary/10 aria-[current=page]:text-primary",
                  )}
                >
                  <span className="grid size-7 shrink-0 place-items-center rounded-lg bg-muted/80">
                    <Icon className="size-4" aria-hidden="true" />
                  </span>
                  {label}
                </ConnectionsLink>
              );
            })}
          </nav>
          <section
            ref={pane}
            aria-label="Connections"
            className="min-h-0 min-w-0 overflow-y-auto"
          >
            <div className="mx-auto max-w-6xl space-y-3 px-4 py-3 connections-wide:space-y-4 connections-wide:px-7 connections-wide:py-6">
              <header className="space-y-1">
                <h1
                  ref={heading}
                  tabIndex={-1}
                  className="text-xl font-semibold tracking-tight focus:outline-none focus-visible:ring-2 focus-visible:ring-ring connections-wide:text-3xl"
                >
                  {section.label}
                </h1>
                <p
                  className={`text-sm text-muted-foreground ${active === "agents" ? "hidden connections-wide:block" : ""}`}
                >
                  {section.description}
                </p>
              </header>
              {active === "agents" && mcp.error && (
                <McpSelectionFeedback mcp={mcp} />
              )}
              {active === "agents" && (
                <AgentsPanel
                  agentName={scopedAgentName}
                  catalog={catalog}
                  mcp={mcp}
                  preferenceScope={preferenceScope}
                />
              )}
              {active === "models" && <ModelAccountsPanel state={models} />}
              {active === "apps" && (
                <ExternalApps
                  origin={backendOrigin}
                  mcp={mcp}
                  catalog={catalog}
                />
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
                    This section is not available for your account on this
                    server.
                  </AlertDescription>
                </Alert>
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
