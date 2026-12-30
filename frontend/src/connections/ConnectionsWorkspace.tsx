import { useLayoutEffect, useMemo, useRef } from "react";
import type { ReactNode, RefObject } from "react";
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
  type AgentDeviceHost,
  type ConnectionsView,
  type NavigateConnections,
  type OpenExternalLink,
} from "./connectionsHost";
import { ConnectionsLink } from "./ConnectionsLink";
import { useConnectionsConsent } from "./ConnectionsConsent";
import { ContactsPanel } from "./ContactsPanel";
import { EgressCredentialsPanel } from "./EgressCredentialsPanel";
import { ExternalApps, McpSelectionFeedback } from "./ExternalApps";
import { MatrixAccount, type MatrixAccountOptions } from "./MatrixAccount";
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
  agentDevice?: AgentDeviceHost;
  matrixAccount?: MatrixAccountOptions;
  onBack: () => void;
  serverPicker?: ReactNode;
  browserAction?: ReactNode;
  onExternalLink?: OpenExternalLink;
}

const sections = {
  agents: {
    label: "Agents & tools",
    description: null,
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
  agentDevice,
  matrixAccount,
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
  const heading = useRef<HTMLHeadingElement>(null);
  const { subscribeConnected, onSettled } = useMemo(() => {
    const events = new EventTarget();
    return {
      subscribeConnected(refresh: () => void) {
        events.addEventListener("settled", refresh);
        return () => events.removeEventListener("settled", refresh);
      },
      onSettled: () => events.dispatchEvent(new Event("settled")),
    };
  }, []);
  const { connect, dialog } = useConnectionsConsent(
    send,
    onExternalLink,
    heading,
    onSettled,
  );
  return (
    <ConnectionsHostContext
      value={{
        request: send,
        agentDevice,
        connect,
        authFlow: "return-code",
        subscribeConnected,
        loadAvatar,
        onExternalLink,
        navigation: { keysEnabled: identity.egress_enabled, navigate },
      }}
    >
      <WorkspaceLayout
        {...layoutProps}
        dialog={dialog}
        heading={heading}
        overviewEntry={matrixAccount && <MatrixAccount {...matrixAccount} />}
      />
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
  overviewEntry,
  heading: sectionHeading,
}: Omit<
  WorkspaceScopeProps,
  "request" | "onExternalLink" | "onBack" | "matrixAccount"
> & {
  onBack?: () => void;
  dialog?: ReactNode;
  notice?: ReactNode;
  overviewEntry?: ReactNode;
  heading?: RefObject<HTMLHeadingElement | null>;
}) {
  const localHeading = useRef<HTMLHeadingElement>(null);
  const heading = sectionHeading ?? localHeading;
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
  }, [active, heading, scopedAgentName]);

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
  const [initial] = identity.display_name.trim().toUpperCase();
  const section = sections[active];
  const direction =
    globalThis.document?.documentElement.dir === "rtl" ? "rtl" : "ltr";
  return (
    <div className="@container/connections-workspace h-full min-h-0 min-w-0 bg-background text-foreground">
      <div className="grid h-full min-h-0 grid-rows-[fit-content(48%)_minmax(0,1fr)] connections-wide:grid-cols-[14.5rem_minmax(0,1fr)] connections-wide:grid-rows-1">
        <header className="flex min-h-0 min-w-0 flex-col overflow-auto border-b bg-muted/70 connections-wide:border-e connections-wide:border-b-0">
          <div className="flex min-w-0 items-center justify-between gap-1 px-3 py-1 connections-wide:px-4 connections-wide:pt-4">
            {onBack && (
              <Button
                variant="ghost"
                className={`h-auto min-h-11 justify-start gap-2 rounded-lg px-2 text-start whitespace-normal text-muted-foreground connections-wide:w-full ${backToOverview ? "hidden connections-wide:inline-flex" : ""}`}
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
                className="min-h-11 gap-2 rounded-lg px-2 text-muted-foreground connections-wide:hidden"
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
                  variant="ghost"
                  aria-label={sectionPickerLabel}
                  aria-description={section.label}
                  className="ms-auto h-auto min-h-11 min-w-0 gap-2 rounded-lg px-2 text-start font-semibold whitespace-normal data-[state=open]:bg-primary/10 connections-wide:hidden"
                >
                  <span className="wrap-anywhere">Connections</span>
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
          <nav
            aria-label={sectionPickerLabel}
            className="hidden space-y-1 px-4 pt-3 pb-6 connections-wide:block"
          >
            <p aria-hidden="true" className="px-2 pb-2 text-sm font-semibold">
              Connections
            </p>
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
                    "h-auto min-h-9 w-full justify-start gap-2 rounded-lg px-2 py-1.5 text-start font-normal wrap-anywhere whitespace-normal text-muted-foreground aria-[current=page]:bg-primary/10 aria-[current=page]:font-semibold aria-[current=page]:text-foreground pointer-coarse:min-h-11",
                  )}
                >
                  <Icon className="size-4 shrink-0" aria-hidden="true" />
                  {label}
                </ConnectionsLink>
              );
            })}
          </nav>
          <div className="connections-account mx-4 mt-auto flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 border-t border-border/75 py-2 connections-wide:items-start connections-wide:py-4">
            <div className="flex min-w-0 grow basis-36 items-start gap-2.5">
              <span
                aria-hidden="true"
                className="grid size-8 shrink-0 place-items-center rounded-full bg-primary/12 text-sm font-semibold text-foreground"
              >
                {initial ? (
                  <bdi>{initial}</bdi>
                ) : (
                  <UserRound className="size-4" />
                )}
              </span>
              <div className="min-w-0 space-y-0.5 wrap-anywhere">
                <p className="text-sm leading-tight font-semibold">
                  <span className="sr-only">Signed in as </span>
                  <bdi>{identity.display_name}</bdi>
                </p>
                <bdi className="block text-xs text-muted-foreground">
                  {identity.matrix_user_id}
                </bdi>
                <div className="min-w-0 max-w-full text-xs text-muted-foreground [&>*]:max-w-full">
                  {serverPicker ?? <bdi>{backendOrigin}</bdi>}
                </div>
              </div>
            </div>
            {browserAction}
          </div>
        </header>
        <div className="grid min-h-0 min-w-0 grid-rows-[fit-content(50%)_minmax(0,1fr)]">
          <div className="connections-pending-sign-in min-w-0 overflow-auto">
            {notice}
            {dialog}
          </div>
          <section
            ref={pane}
            aria-label="Connections"
            className="min-h-0 min-w-0 overflow-y-auto"
          >
            <div
              className={cn(
                "mx-auto space-y-4 px-4 py-5 connections-wide:space-y-5 connections-wide:px-8 connections-wide:py-8",
                active === "agents" || active === "keys"
                  ? "max-w-[78rem]"
                  : "max-w-[55rem]",
              )}
            >
              <header className="space-y-1">
                <h1
                  ref={heading}
                  tabIndex={-1}
                  className="w-fit rounded-sm text-[1.375rem] leading-tight font-semibold tracking-tight focus:outline-none focus-visible:ring-2 focus-visible:ring-ring connections-wide:text-2xl"
                >
                  {section.label}
                </h1>
                {section.description && (
                  <p className="text-sm text-muted-foreground">
                    {section.description}
                  </p>
                )}
              </header>
              {active === "agents" && !scopedAgentName && overviewEntry}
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
