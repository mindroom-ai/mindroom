import { useCallback, useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronRight, RefreshCw } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useConnectionsHost, useConnectionsRefresh } from "./connectionsHost";
import {
  PASSED_THROUGH,
  accountReuseDescription,
  deleteServiceWarning,
  passThroughCaption,
  personalScopeLine,
  removeLimitWarning,
  sharedAgentNote,
} from "./accountCopy";
import { AgentIdentity } from "./AgentAvatar";
import { breakAfterUnderscores } from "./breakAfterUnderscores";
import { InactiveServices } from "./EgressInactiveServices";
import { DiscardEditsNotice, EgressServiceEditor } from "./EgressServiceEditor";
import { firstFreeName } from "./egressServiceForm";
import { configPlaceholderOwners } from "./egressServiceNotes";
import {
  keysSetText,
  type RowAgent,
  type ServiceEditing,
} from "./egressRowText";
import { AccountReuseDialog, REUSE_BODY } from "./EgressServiceItem";
import {
  EgressServiceRowGroup,
  keyPath,
  servicePath,
} from "./EgressServiceRowGroup";
import { EgressServiceTable } from "./EgressServiceTable";
import {
  errorText,
  type RequestErrorMessages,
  type requestConnection,
} from "./request";
import { STACKED, STACKED_CELL, STACKED_LABEL } from "./stackedTable";
import type {
  AuthoredEgressService,
  EgressAccess,
  EgressCredentialAgent,
  EgressCredentialList,
  EgressCredentialService,
  EgressLogRecord,
  EgressOAuthLogin,
  EgressPreset,
  EgressPresetCatalog,
} from "./types";

const LOG_LIMIT = 50;
/** How many of the newest requests the table shows before Show all. */
const LOG_PREVIEW = 10;
const SERVICE_ERROR_MESSAGES: RequestErrorMessages = {
  forbidden: "You are not allowed to change the services of this agent.",
  // The server says why, such as that a shared agent needs a credential manager.
  forbiddenDetail: true,
  notFound:
    "This agent or service is no longer available. Reload the page to update the list.",
};

type EditorState = (
  | {
      kind: "add";
      /** Names this Add, which stays the same while the editor state is replaced. */
      session: symbol;
      /** Add a limit on GitHub repositories, which has no key of its own. */
      restrictOnly?: boolean;
    }
  | { kind: "edit"; name: string; service: AuthoredEgressService }
) & {
  /**
   * Another service's Edit, pressed while this editor had unsaved changes. It
   * lives here so that closing the editor drops it.
   */
  pendingEdit?: EgressCredentialService;
};

type LogState =
  | { kind: "loading" }
  | { kind: "ready"; records: EgressLogRecord[] }
  | { kind: "error"; message: string };

function loadPresets(
  send: typeof requestConnection,
  signal: AbortSignal,
): Promise<EgressPresetCatalog> {
  return send<EgressPresetCatalog>("/api/connections/egress/presets", signal);
}

/**
 * Recent brokered requests for one agent, loaded when the table is opened: the
 * caller's own, or with `everyone` (a shared or unscoped agent the caller
 * manages) every requester's, with a User column. `shared` marks a shared or
 * unscoped agent, whose credential managers can see the requests too.
 */
function RecentRequests({
  agentName,
  shared,
  everyone,
}: {
  agentName: string;
  shared: boolean;
  everyone: boolean;
}) {
  const { request: requestConnection } = useConnectionsHost();
  const [open, setOpen] = useState(false);
  const [log, setLog] = useState<LogState>({ kind: "loading" });
  const [showAll, setShowAll] = useState(false);
  const request = useRef<AbortController | null>(null);

  const load = useCallback(async () => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setLog({ kind: "loading" });
    try {
      const data = await requestConnection<{ records: EgressLogRecord[] }>(
        `/api/connections/egress/logs?agent_name=${encodeURIComponent(agentName)}&limit=${LOG_LIMIT}`,
        controller.signal,
      );
      if (!controller.signal.aborted)
        setLog({ kind: "ready", records: data.records });
    } catch (cause) {
      if (!controller.signal.aborted)
        setLog({
          kind: "error",
          message: errorText(
            cause,
            "Could not load your recent requests. Try again.",
          ),
        });
    }
  }, [agentName, requestConnection]);

  useEffect(() => () => request.current?.abort(), []);

  const toggle = () => {
    if (!open) void load();
    setOpen(!open);
  };

  // The newest come first, so the first few are the ones to look at.
  const records = log.kind === "ready" ? log.records : [];
  const shownRecords = showAll ? records : records.slice(0, LOG_PREVIEW);

  return (
    <div className="border-t border-border/60">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={open ? `egress-log-${agentName}` : undefined}
        onClick={toggle}
        className="flex w-full items-center justify-between gap-3 px-5 py-3 text-left text-sm font-medium hover:bg-foreground/[0.035] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
      >
        Recent requests
        <ChevronDown
          aria-hidden="true"
          className={`h-4 w-4 text-muted-foreground transition-transform motion-reduce:transition-none ${open ? "rotate-180" : ""}`}
        />
      </button>
      {open && (
        <div id={`egress-log-${agentName}`} className="space-y-2 px-5 pb-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs text-muted-foreground">
              {everyone
                ? `The last ${LOG_LIMIT} requests through this agent's sandbox, from everyone who uses it, newest first.`
                : `Your last ${LOG_LIMIT} requests through this agent's sandbox, newest first.`}{" "}
              Only the method, host, and path are kept, never what was sent.
            </p>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={log.kind === "loading"}
              onClick={() => void load()}
            >
              <RefreshCw className="mr-2 h-3.5 w-3.5" aria-hidden="true" />
              Refresh
            </Button>
          </div>
          {log.kind === "loading" && (
            <p role="status" className="text-sm text-muted-foreground">
              Loading recent requests…
            </p>
          )}
          {log.kind === "error" && (
            <Alert variant="destructive" className="p-2">
              <AlertDescription>{log.message}</AlertDescription>
            </Alert>
          )}
          {log.kind === "ready" && log.records.length === 0 && (
            <p className="text-sm text-muted-foreground">
              No requests logged yet.
            </p>
          )}
          {log.kind === "ready" && log.records.length > 0 && (
            <div className="overflow-x-auto rounded-md border border-border/60">
              <table
                aria-label={`Recent requests for ${agentName}`}
                className={`w-full text-left text-sm ${STACKED.table}`}
              >
                <caption className="px-3 py-2 text-left text-xs text-muted-foreground max-sm:block">
                  {passThroughCaption(shared, everyone)}
                </caption>
                <thead
                  className={`bg-muted/40 text-xs text-muted-foreground ${STACKED.head}`}
                >
                  <tr>
                    {[
                      "Time",
                      ...(everyone ? ["User"] : []),
                      "Method",
                      "Host",
                      "Path",
                      "Service",
                      "Status",
                    ].map((column) => (
                      <th key={column} className="px-3 py-2 font-medium">
                        {column}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className={STACKED.body}>
                  {shownRecords.map((record, index) => {
                    const refusal =
                      record.code ??
                      (record.kind === "denied" ? "refused" : null);
                    // A tunnel the broker only relayed carries no key; a refused one never opened.
                    const passedThrough =
                      record.method === "CONNECT" &&
                      record.service === null &&
                      refusal === null;
                    const cell = `px-3 py-2 ${STACKED_CELL} ${STACKED_LABEL} max-sm:py-1`;
                    return (
                      <tr
                        // The log has no unique ids and can repeat identical requests.
                        key={`${record.at}-${index}`}
                        className={`border-t border-border/60 ${STACKED.row} max-sm:py-2`}
                      >
                        <td
                          data-label="Time"
                          className={`whitespace-nowrap ${cell}`}
                        >
                          {new Date(record.at).toLocaleString()}
                        </td>
                        {everyone && (
                          <td data-label="User" className={`break-all ${cell}`}>
                            {record.requester_id ?? "-"}
                          </td>
                        )}
                        <td
                          data-label="Method"
                          className={`font-mono text-xs ${cell}`}
                        >
                          {record.method}
                        </td>
                        <td data-label="Host" className={cell}>
                          {record.host}
                        </td>
                        <td
                          data-label="Path"
                          className={`font-mono text-xs sm:max-w-[14rem] sm:truncate ${cell}`}
                          title={record.path}
                        >
                          {record.path || "-"}
                        </td>
                        <td data-label="Service" className={cell}>
                          {passedThrough
                            ? PASSED_THROUGH
                            : (record.service ?? "-")}
                        </td>
                        <td data-label="Status" className={cell}>
                          <Badge
                            variant={
                              record.status >= 400 ? "destructive" : "secondary"
                            }
                            className="font-normal"
                          >
                            {record.status}
                          </Badge>
                          {refusal && (
                            <div className="mt-1 text-xs text-muted-foreground">
                              {breakAfterUnderscores(refusal)}
                            </div>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
          {records.length > LOG_PREVIEW && (
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => setShowAll(!showAll)}
            >
              {showAll
                ? `Show latest ${LOG_PREVIEW}`
                : `Show all (${records.length})`}
            </Button>
          )}
        </div>
      )}
    </div>
  );
}

/** One agent's services with their editor and request log. */
function AgentSection({
  agent,
  catalog,
  onChanged,
}: {
  agent: EgressCredentialAgent;
  /** The presets and account logins, which say where another account can be added; `null` until they load. */
  catalog: EgressPresetCatalog | null;
  onChanged: () => void;
}) {
  const { request: requestConnection } = useConnectionsHost();
  const [editor, setEditor] = useState<EditorState | null>(null);
  const [editorDirty, setEditorDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [signInNext, setSignInNext] =
    useState<ServiceEditing["signInNext"]>(null);
  const operation = useRef<AbortController | null>(null);

  useEffect(() => () => operation.current?.abort(), []);

  const newOperation = () => {
    operation.current?.abort();
    const controller = new AbortController();
    operation.current = controller;
    return controller;
  };

  const setPendingEdit = (pendingEdit?: EgressCredentialService) =>
    setEditor((current) => current && { ...current, pendingEdit });

  const edit = async (service: EgressCredentialService) => {
    setPendingEdit(undefined);
    const controller = newOperation();
    setError(null);
    try {
      const authored = await requestConnection<AuthoredEgressService>(
        servicePath(agent.agent_name, service.name),
        controller.signal,
        "GET",
        {},
        SERVICE_ERROR_MESSAGES,
      );
      if (!controller.signal.aborted)
        setEditor({ kind: "edit", name: service.name, service: authored });
    } catch (cause) {
      if (!controller.signal.aborted)
        setError(errorText(cause, "Could not load the service. Try again."));
    }
  };

  // Writes are not interrupted by another action: the rows stay disabled
  // meanwhile. Resolves to whether the write still counts, which it does not
  // once another action took its place.
  const write = async (
    path: string,
    method: string,
    body?: object,
    headers?: Record<string, string>,
  ) => {
    const controller = newOperation();
    setSaving(true);
    try {
      await requestConnection<void>(
        path,
        controller.signal,
        method,
        body,
        SERVICE_ERROR_MESSAGES,
        headers,
      );
    } finally {
      setSaving(false);
    }
    return !controller.signal.aborted;
  };

  // The editor stays open after the service is written: it saves the key next
  // and closes through `onClose`, so a key that fails can be reported there.
  // An Add only creates until its own create succeeded: it never replaces a
  // service of that name, nor takes its key, whatever the listing shows.
  const created = useRef<symbol | null>(null);
  const save = async (name: string, service: AuthoredEgressService) => {
    const session = editor?.kind === "add" ? editor.session : null;
    const adding = session !== null && created.current !== session;
    const headers = adding ? { "If-None-Match": "*" } : undefined;
    const path = servicePath(agent.agent_name, name);
    if (!(await write(path, "PUT", service, headers))) return;
    if (adding) created.current = session;
    onChanged();
  };

  const saveKey = async (secret: string, name: string) => {
    if (await write(keyPath(agent.agent_name, name), "PUT", { secret }))
      onChanged();
  };

  const remove = async (name: string) => {
    if (!(await write(servicePath(agent.agent_name, name), "DELETE"))) return;
    setEditor((current) =>
      current?.kind === "edit" && current.name === name ? null : current,
    );
    onChanged();
  };

  // Opening another service's editor would throw away what is typed in this one.
  const requestEdit = (service: EgressCredentialService) => {
    if (editor !== null && editorDirty) setPendingEdit(service);
    else void edit(service);
  };

  // A service added from a preset takes its next free name.
  const freeName = (presetId: string) =>
    firstFreeName(presetId, [
      ...agent.services.map((service) => service.name),
      ...agent.inactive_services.map((service) => service.name),
    ]);
  // The caller's own connected logins whose preset's hosts no service of this
  // personal agent covers, nor an ignored one with that login. Only accounts
  // of each user's own (GitHub, Atlassian); the others have their own choice.
  const logins =
    agent.can_manage && !agent.shared ? (agent.oauth_logins ?? []) : [];
  const suggestions = logins.flatMap((login) => {
    const preset = catalog?.presets.find(
      (option) => option.oauth_provider === login.provider,
    );
    const own = catalog?.oauth_providers.some(
      (option) => option.id === login.provider && option.requester_scoped,
    );
    // A rule covers a host as the broker matches it: `*.github.com` takes one more label.
    const covers = (rule: string, host: string) =>
      rule === host ||
      (rule.startsWith("*.") &&
        host.endsWith(rule.slice(1)) &&
        !host.slice(0, 1 - rule.length).includes("."));
    const hosts = preset?.rules.map((rule) => rule.host) ?? [];
    const taken =
      agent.services.some(
        (s) =>
          s.oauth?.provider === login.provider ||
          s.rules.some((r) => hosts.some((host) => covers(r.host, host))),
      ) ||
      agent.inactive_services.some((s) => s.oauth_provider === login.provider);
    return preset && own && login.connected && !taken
      ? [{ login, preset }]
      : [];
  });
  // Asked before a service is added to use a connected login: nothing is written before Continue.
  const [consent, setConsent] = useState<{
    name: string;
    login: EgressOAuthLogin;
    preset?: EgressPreset;
    resolve: (allow: (() => Promise<unknown>) | null) => void;
  } | null>(null);
  const [access, setAccess] = useState<EgressAccess>("read");
  const readOnly = consent?.preset?.read_only_supported === true;
  const confirmAccount = (
    name: string,
    login: EgressOAuthLogin,
    preset?: EgressPreset,
  ) =>
    new Promise<(() => Promise<unknown>) | null>((resolve) => {
      setAccess("read");
      setConsent({ name, login, preset, resolve });
    });
  const addLogin = async (preset: EgressPreset, login: EgressOAuthLogin) => {
    const name = freeName(preset.id);
    const allow = await confirmAccount(name, login, preset);
    if (!allow) return;
    setError(null);
    try {
      const path = servicePath(agent.agent_name, name);
      const create = { "If-None-Match": "*" };
      if (await write(path, "PUT", { preset: preset.id }, create))
        await allow();
    } catch (cause) {
      setError(errorText(cause, "Could not use the account. Try again."));
      onChanged();
    }
  };

  const pendingEdit = editor?.pendingEdit;
  const serviceEditing: ServiceEditing = {
    editableSource: "user",
    disabled: saving,
    editingName: editor?.kind === "edit" ? editor.name : null,
    onEdit: requestEdit,
    onDelete: (service) => remove(service.name),
    // Deleting a limit gives back what it narrowed instead.
    deleteWarning: (service) =>
      (service.restrict_only ? removeLimitWarning : deleteServiceWarning)(
        agent.scope,
        agent.agent_display_name,
        agent.scope_agents,
      ),
    onLimitToRepositories: () => {
      setError(null);
      setEditor({ kind: "add", session: Symbol(), restrictOnly: true });
    },
    limitDisabled: editor !== null,
    signInNext,
    onSignInOpened: () => setSignInNext(null),
    // From the preset with the row's login, on a personal agent, where the
    // accounts are not each user's own (GitHub, Atlassian) or a service account,
    // for a row on the tools' account. The new service takes the preset's next
    // free name and no display name, and its row asks to sign in next.
    addAccount: ({ oauth, separate_account }) => {
      const login =
        agent.can_manage &&
        !agent.shared &&
        !separate_account &&
        oauth?.connected &&
        !oauth.service_account &&
        catalog?.oauth_providers.find(
          (option) => option.id === oauth.provider && !option.requester_scoped,
        );
      const preset =
        login &&
        catalog?.presets.find((option) => option.oauth_provider === login.id);
      if (!preset) return null;
      const name = freeName(preset.id);
      return () => {
        setError(null);
        write(servicePath(agent.agent_name, name), "PUT", {
          preset: preset.id,
          oauth_separate_account: true,
        }).then(
          (counts) => {
            if (!counts) return;
            onChanged();
            setSignInNext({ name, provider: login.id });
          },
          (cause) =>
            setError(errorText(cause, "Could not add the account. Try again.")),
        );
      };
    },
  };
  const rowAgent: RowAgent = {
    displayName: agent.agent_display_name,
    shared: agent.shared,
    scope: agent.scope,
    managers: agent.managers,
    services: agent.services,
  };
  const scopeLine = agent.shared
    ? sharedAgentNote(agent.can_manage, agent.managers)
    : personalScopeLine(agent.scope);
  const groups = [
    {
      label: "From your administrator",
      services: agent.services.filter((service) => service.source === "config"),
    },
    {
      label: agent.shared ? "Added by its credential managers" : "Added by you",
      services: agent.services.filter((service) => service.source !== "config"),
    },
  ].filter((group) => group.services.length > 0);

  return (
    <section
      id={`egress-agent-panel-${agent.agent_name}`}
      aria-labelledby={`egress-agent-${agent.agent_name}`}
      className="bg-background"
    >
      {(scopeLine || agent.can_manage) && (
        <div className="flex flex-wrap items-center gap-3 px-5 py-3">
          {scopeLine && (
            <p className="text-sm text-muted-foreground">{scopeLine}</p>
          )}
          {agent.can_manage && (
            <Button
              size="sm"
              variant="outline"
              className="ml-auto"
              disabled={editor !== null}
              aria-label={`Add service for ${agent.agent_display_name}`}
              onClick={() => {
                setError(null);
                setEditor({ kind: "add", session: Symbol() });
              }}
            >
              Add service
            </Button>
          )}
        </div>
      )}
      {error && (
        <Alert variant="destructive" className="m-4 w-auto p-2">
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}
      {pendingEdit && (
        <DiscardEditsNotice
          onDiscard={() => void edit(pendingEdit)}
          onKeep={() => setPendingEdit(undefined)}
        />
      )}
      {editor && (
        <div className="border-y border-border/60">
          <EgressServiceEditor
            key={editor.kind === "add" ? "add" : `edit:${editor.name}`}
            context="personal"
            sharedTarget={agent.shared}
            name={editor.kind === "edit" ? editor.name : undefined}
            service={editor.kind === "edit" ? editor.service : null}
            initialRestrictOnly={
              editor.kind === "add" && editor.restrictOnly === true
            }
            takenNames={agent.services.map((service) => service.name)}
            configPlaceholders={configPlaceholderOwners(agent.services)}
            agentServices={agent.services}
            scope={agent.scope}
            agentName={agent.agent_display_name}
            scopeAgents={agent.scope_agents}
            loadPresets={(signal) => loadPresets(requestConnection, signal)}
            onDirtyChange={setEditorDirty}
            onSave={save}
            // A service that gets an account of its own signs in to it next, from its row.
            logins={logins}
            confirmAccount={confirmAccount}
            onSignIn={(name, provider) => setSignInNext({ name, provider })}
            saveKey={saveKey}
            onDelete={
              editor.kind === "edit" ? () => remove(editor.name) : undefined
            }
            onClose={() => setEditor(null)}
          />
        </div>
      )}
      {suggestions.map(({ login, preset }) => (
        <div
          key={login.provider}
          className="flex flex-wrap items-center gap-3 border-t border-border/60 px-5 py-3"
        >
          <p className="text-sm text-muted-foreground">
            Your {login.display_name} account
            {login.account_label ? ` ${login.account_label}` : ""} is connected
            for MindRoom's tools. Let this agent's commands use it too.
          </p>
          <Button
            size="sm"
            variant="outline"
            className="ml-auto"
            disabled={saving || editor !== null}
            aria-label={`Use your ${login.display_name} account for ${agent.agent_display_name}`}
            onClick={() => void addLogin(preset, login)}
          >
            Use it
          </Button>
        </div>
      ))}
      {consent && (
        <AccountReuseDialog
          open
          title={`Use your ${consent.login.display_name} account for Agent Keys?`}
          description={accountReuseDescription({
            provider: consent.login.display_name,
            account:
              consent.login.account_label ??
              `the connected ${consent.login.display_name} account`,
            service: consent.preset?.display_name ?? consent.name,
            sharedAgent: null,
            unscoped: false,
            readOnly: readOnly && access === "read",
            oneAgent: false,
          })}
          confirmLabel="Let commands use it"
          access={access}
          onAccessChange={readOnly ? setAccess : null}
          onCancel={() => setConsent(consent.resolve(null) ?? null)}
          onContinue={() => {
            const reuse = `${keyPath(agent.agent_name, consent.name)}/oauth-reuse`;
            const body = readOnly ? { ...REUSE_BODY, access } : REUSE_BODY;
            consent.resolve(() => write(reuse, "PUT", body).then(onChanged));
            setConsent(null);
          }}
        />
      )}
      {agent.services.length || agent.inactive_services.length ? (
        <EgressServiceTable label={`Services for ${agent.agent_display_name}`}>
          {groups.map((group) => (
            <EgressServiceRowGroup
              key={group.label}
              label={group.label}
              agentName={agent.agent_name}
              services={group.services}
              onChanged={onChanged}
              serviceEditing={serviceEditing}
              agent={rowAgent}
            />
          ))}
          <InactiveServices
            services={agent.inactive_services}
            disabled={saving}
            onDelete={agent.can_manage ? remove : undefined}
          />
        </EgressServiceTable>
      ) : (
        <p className="border-t border-border/60 px-5 py-4 text-sm text-muted-foreground">
          No services are configured yet.
        </p>
      )}
      <RecentRequests
        agentName={agent.agent_name}
        shared={agent.shared}
        everyone={agent.shared && agent.can_manage}
      />
    </section>
  );
}

/** One agent's row, with its services below it while it is open. */
function AgentRow({
  agent,
  catalog,
  open,
  onToggle,
  onChanged,
}: {
  agent: EgressCredentialAgent;
  catalog: EgressPresetCatalog | null;
  open: boolean;
  onToggle: () => void;
  onChanged: () => void;
}) {
  return (
    <>
      <tr
        className={`border-t transition-colors hover:bg-muted/30 ${STACKED.row} max-sm:px-0 max-sm:py-2 ${open ? "bg-muted/30" : ""}`}
      >
        <td className={`px-5 py-4 ${STACKED_CELL} max-sm:px-4 max-sm:py-1.5`}>
          <button
            type="button"
            className="flex w-full items-center gap-3 rounded-md text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            aria-label={`${open ? "Collapse" : "Expand"} ${agent.agent_display_name}`}
            aria-describedby={`egress-agent-${agent.agent_name}-type`}
            aria-expanded={open}
            aria-controls={`egress-agent-panel-${agent.agent_name}`}
            onClick={onToggle}
          >
            {open ? (
              <ChevronDown
                className="h-4 w-4 shrink-0 text-muted-foreground"
                aria-hidden="true"
              />
            ) : (
              <ChevronRight
                className="h-4 w-4 shrink-0 text-muted-foreground"
                aria-hidden="true"
              />
            )}
            <AgentIdentity
              agent={{ agent_name: agent.agent_name, is_shared: agent.shared }}
              displayName={agent.agent_display_name}
              nameId={`egress-agent-${agent.agent_name}`}
            />
          </button>
        </td>
        <td
          data-label="Keys and accounts"
          className={`px-5 py-4 text-muted-foreground tabular-nums ${STACKED_CELL} ${STACKED_LABEL} max-sm:px-4 max-sm:py-1.5`}
        >
          {keysSetText(agent.services)}
        </td>
      </tr>
      {/* Hidden rather than removed, so closing the row keeps an open editor
          and lets a write under way finish. */}
      <tr className={STACKED.row} hidden={!open}>
        <td
          colSpan={2}
          className={`border-t border-border/60 p-0 ${STACKED_CELL}`}
        >
          <AgentSection agent={agent} catalog={catalog} onChanged={onChanged} />
        </td>
      </tr>
    </>
  );
}

/** Personal page to connect accounts or set the API keys the egress broker injects for each agent. */
export function EgressCredentialsPanel({ agentName }: { agentName?: string }) {
  const { request: requestConnection, embedded } = useConnectionsHost();
  const region = useRef<HTMLDivElement>(null);
  const [agents, setAgents] = useState<EgressCredentialAgent[] | null>(null);
  const [catalog, setCatalog] = useState<EgressPresetCatalog | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<ReadonlySet<string>>(
    () => new Set(agentName ? [agentName] : []),
  );
  const request = useRef<AbortController | null>(null);
  const loaded = agents !== null;

  const load = useCallback(async () => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    try {
      const data = await requestConnection<EgressCredentialList>(
        "/api/connections/egress",
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setAgents(data.agents);
      setError(null);
    } catch (cause) {
      if (!controller.signal.aborted)
        setError(
          errorText(
            cause,
            "Could not load your API keys. Reload this page to try again.",
          ),
        );
    }
  }, [requestConnection]);

  useEffect(() => {
    void load();
    return () => request.current?.abort();
  }, [load]);
  useConnectionsRefresh(load);

  // Without the presets the rows only leave out Add another account.
  useEffect(() => {
    const controller = new AbortController();
    void loadPresets(requestConnection, controller.signal).then(
      (next) => {
        if (!controller.signal.aborted) setCatalog(next);
      },
      () => {},
    );
    return () => controller.abort();
  }, [requestConnection]);

  // The linked agent's row exists only once the listing is in, after the browser looked for it.
  useEffect(() => {
    if (loaded && agentName) {
      const id = `egress-agent-${agentName}`;
      const heading = Array.from(
        region.current?.querySelectorAll("span[id]") ?? [],
      ).find((item) => item.id === id);
      heading?.scrollIntoView({ block: "nearest" });
    }
  }, [agentName, loaded]);

  const toggle = (agentName: string) =>
    setOpen((current) => {
      const next = new Set(current);
      if (!next.delete(agentName)) next.add(agentName);
      return next;
    });

  return (
    <div ref={region} className="space-y-6">
      {embedded && (
        <details className="rounded-2xl border bg-card px-4 py-3 text-sm">
          <summary className="cursor-pointer font-medium">
            How Agent Keys works
          </summary>
          <p className="mt-2 text-muted-foreground">
            MindRoom adds saved keys to matching requests; agents cannot read
            them back. A website can return a key in its response, so only add
            keys for sites you trust.
          </p>
        </details>
      )}
      {error && (
        <Alert variant="destructive">
          <AlertDescription>{error}</AlertDescription>
          <Button
            variant="outline"
            size="sm"
            className="mt-3"
            onClick={() => void load()}
          >
            Retry Agent Keys
          </Button>
        </Alert>
      )}
      {!agents && !error && <p role="status">Loading your API keys…</p>}
      {embedded &&
        agents &&
        agentName &&
        !agents.some((agent) => agent.agent_name === agentName) && (
          <Alert>
            <AlertDescription>
              This agent is not available on this server.
            </AlertDescription>
          </Alert>
        )}
      {agents?.length === 0 && (
        <p className="text-sm text-muted-foreground">
          None of the agents available to you use Agent Keys.
        </p>
      )}
      {agents && agents.length > 0 && (
        <div className="overflow-hidden rounded-2xl border bg-card shadow-sm">
          <div className="flex items-center gap-2 border-b px-5 py-4">
            <h2 className="font-semibold">Agents</h2>
            <span className="rounded-md bg-muted px-2 py-0.5 text-xs text-muted-foreground">
              {agents.length}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table
              aria-label="Agents"
              className={`w-full text-sm sm:min-w-[680px] ${STACKED.table}`}
            >
              <thead
                className={`bg-muted/30 text-left text-xs text-muted-foreground ${STACKED.head}`}
              >
                <tr>
                  {["Agent", "Keys and accounts"].map((column) => (
                    <th
                      key={column}
                      scope="col"
                      className="px-5 py-3 font-medium"
                    >
                      {column}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className={STACKED.body}>
                {agents.map((agent) => (
                  <AgentRow
                    key={agent.agent_name}
                    agent={agent}
                    catalog={catalog}
                    open={open.has(agent.agent_name)}
                    onToggle={() => toggle(agent.agent_name)}
                    onChanged={() => void load()}
                  />
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
