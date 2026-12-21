import { useEffect, useRef, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  accountReuseDescription,
  deleteServiceWarning,
  disableServiceWarning,
  personalScopeLine,
  removeLimitWarning,
  sharedAgentNote,
} from "./accountCopy";
import { ConfirmDialog } from "./ConfirmDialog";
import { useConnectionsHost } from "./connectionsHost";
import { InactiveServices } from "./EgressInactiveServices";
import { EgressRecentRequests } from "./EgressRecentRequests";
import { DiscardEditsNotice, EgressServiceEditor } from "./EgressServiceEditor";
import { firstFreeName } from "./egressServiceForm";
import { AccountReuseDialog, REUSE_BODY } from "./EgressServiceItem";
import { configPlaceholderOwners } from "./egressServiceNotes";
import type { RowAgent, ServiceEditing } from "./egressRowText";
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
import type {
  AuthoredEgressService,
  EgressAccess,
  EgressCredentialAgent,
  EgressCredentialService,
  EgressOAuthLogin,
  EgressPreset,
  EgressPresetCatalog,
} from "./types";

const CREATE_ONLY = { "If-None-Match": "*" };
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
  pendingEdit?: string;
};

export function loadPresets(
  send: typeof requestConnection,
  signal: AbortSignal,
): Promise<EgressPresetCatalog> {
  return send<EgressPresetCatalog>("/api/connections/egress/presets", signal);
}

/** One agent's services with their editor and request log. */
export function EgressAgentSection({
  agent,
  catalog,
  onChanged,
  signInScope,
}: {
  agent: EgressCredentialAgent;
  /** The presets and account logins, which say where another account can be added; `null` until they load. */
  catalog: EgressPresetCatalog | null;
  onChanged: () => void;
  signInScope?: AbortSignal;
}) {
  const { request: requestConnection } = useConnectionsHost();
  const [editor, setEditor] = useState<EditorState | null>(null);
  const [editorDirty, setEditorDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [disabling, setDisabling] = useState<EgressCredentialService | null>(
    null,
  );
  const [error, setError] = useState<string | null>(null);
  const [signInNext, setSignInNext] =
    useState<ServiceEditing["signInNext"]>(null);
  // The click or editor submit keeps this callback from its own opening.
  const queueSignIn = (name: string, provider: string) => {
    if (!signInScope?.aborted)
      setSignInNext({ name, provider, scope: signInScope });
  };
  const operation = useRef<AbortController | null>(null);
  const editRead = useRef<AbortController | null>(null);

  useEffect(() => () => operation.current?.abort(), []);

  const newOperation = () => {
    operation.current?.abort();
    const controller = new AbortController();
    operation.current = controller;
    return controller;
  };

  const openAdd = (restrictOnly = false) => {
    editRead.current?.abort();
    setError(null);
    setEditor({ kind: "add", session: Symbol(), restrictOnly });
  };

  const setPendingEdit = (pendingEdit?: string) =>
    setEditor((current) => current && { ...current, pendingEdit });

  const edit = async (name: string) => {
    setPendingEdit(undefined);
    const controller = newOperation();
    editRead.current = controller;
    setError(null);
    try {
      const authored = await requestConnection<AuthoredEgressService>(
        servicePath(agent.agent_name, name),
        controller.signal,
        "GET",
        {},
        SERVICE_ERROR_MESSAGES,
      );
      if (!controller.signal.aborted)
        setEditor({ kind: "edit", name, service: authored });
    } catch (cause) {
      if (!controller.signal.aborted)
        setError(errorText(cause, "Could not load the service. Try again."));
    } finally {
      if (editRead.current === controller) editRead.current = null;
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

  const createService = (name: string, service: AuthoredEgressService) =>
    write(servicePath(agent.agent_name, name), "PUT", service, CREATE_ONLY);

  // The editor stays open after the service is written: it saves the key next
  // and closes through `onClose`, so a key that fails can be reported there.
  // An Add only creates until its own create succeeded: it never replaces a
  // service of that name, nor takes its key, whatever the listing shows.
  const created = useRef<symbol | null>(null);
  const save = async (name: string, service: AuthoredEgressService) => {
    const session = editor?.kind === "add" ? editor.session : null;
    const adding = session !== null && created.current !== session;
    const headers = adding ? CREATE_ONLY : undefined;
    const path = servicePath(agent.agent_name, name);
    if (!(await write(path, "PUT", service, headers))) return;
    if (adding) created.current = session;
    onChanged();
  };

  const saveKey = async (secret: string, name: string) => {
    if (await write(keyPath(agent.agent_name, name), "PUT", { secret }))
      onChanged();
  };

  const setEnabled = async (name: string, enabled: boolean) => {
    const path = `${servicePath(agent.agent_name, name)}/enabled`;
    setError(null);
    if (await write(path, "PUT", { enabled })) onChanged();
  };

  const remove = async (name: string) => {
    if (!(await write(servicePath(agent.agent_name, name), "DELETE"))) return;
    setEditor((current) =>
      current?.kind === "edit" && current.name === name ? null : current,
    );
    onChanged();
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
      if (signInScope?.aborted) return resolve(null);
      const cancel = () => {
        setConsent(null);
        resolve(null);
      };
      signInScope?.addEventListener("abort", cancel, { once: true });
      setAccess("read");
      setConsent({
        name,
        login,
        preset,
        resolve: (allow) => {
          signInScope?.removeEventListener("abort", cancel);
          resolve(allow);
        },
      });
    });
  const finishConsent = (allow: boolean) => {
    if (!consent) return;
    if (allow) {
      const reuse = `${keyPath(agent.agent_name, consent.name)}/oauth-reuse`;
      const body = readOnly ? { ...REUSE_BODY, access } : REUSE_BODY;
      consent.resolve(() => write(reuse, "PUT", body).then(onChanged));
    } else consent.resolve(null);
    setConsent(null);
  };
  const addLogin = async (preset: EgressPreset, login: EgressOAuthLogin) => {
    const name = freeName(preset.id);
    const allow = await confirmAccount(name, login, preset);
    if (!allow) return;
    setError(null);
    try {
      if (await createService(name, { preset: preset.id })) await allow();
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
    // Opening another service's editor would throw away what is typed in this one.
    onEdit: ({ name }) => {
      if (editor !== null && editorDirty) setPendingEdit(name);
      else void edit(name);
    },
    onDisable: agent.can_manage ? setDisabling : undefined,
    onDelete: (service) => remove(service.name),
    // Deleting a limit gives back what it narrowed instead.
    deleteWarning: (service) =>
      (service.restrict_only ? removeLimitWarning : deleteServiceWarning)(
        agent.scope,
        agent.agent_display_name,
        agent.scope_agents,
      ),
    onLimitToRepositories: () => openAdd(true),
    limitDisabled: editor !== null,
    signInScope,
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
        createService(name, {
          preset: preset.id,
          oauth_separate_account: true,
        }).then(
          (counts) => {
            if (!counts) return;
            onChanged();
            queueSignIn(name, login.id);
          },
          (cause) => {
            setError(errorText(cause, "Could not add the account. Try again."));
            onChanged();
          },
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
              onClick={() => openAdd()}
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
      {disabling && (
        <ConfirmDialog
          open
          title={`Disable ${disabling.display_name}?`}
          description={disableServiceWarning(
            agent.scope,
            agent.agent_display_name,
            agent.scope_agents,
            disabling.restrict_only,
          )}
          confirmLabel="Disable service"
          destructive={false}
          onCancel={() => setDisabling(null)}
          onConfirm={() => {
            setDisabling(null);
            setEnabled(disabling.name, false).catch((cause) =>
              setError(
                errorText(cause, "Could not disable the service. Try again."),
              ),
            );
          }}
        />
      )}
      {pendingEdit !== undefined && (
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
            onSignIn={queueSignIn}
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
          onCancel={() => finishConsent(false)}
          onContinue={() => finishConsent(true)}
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
            onEnable={
              agent.can_manage ? (name) => setEnabled(name, true) : undefined
            }
            onDelete={agent.can_manage ? remove : undefined}
          />
        </EgressServiceTable>
      ) : (
        <p className="border-t border-border/60 px-5 py-4 text-sm text-muted-foreground">
          No services are configured yet.
        </p>
      )}
      <EgressRecentRequests
        agentName={agent.agent_name}
        shared={agent.shared}
        everyone={agent.shared && agent.can_manage}
      />
    </section>
  );
}
