import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Copy, ExternalLink } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { ConfirmDialog } from "./ConfirmDialog";
import { ConnectionIcon } from "./ConnectionIcon";
import { ConnectionUsage } from "./ConnectionUsage";
import { ConnectionsExternalLink } from "./ConnectionsLink";
import { useConnectionsHost } from "./connectionsHost";
import { errorText, type requestConnection } from "./request";
import { StatusLabel } from "./ToolRow";
import type {
  ModelAccount,
  ModelAccountChallenge,
  ModelAccountsResponse,
  ModelAccountUsage,
  SharedModelAccount,
} from "./types";

const expired = "Codex sign-in expired. Try again.";
type Action = "connect" | "cancel" | "disconnect";
type Account = ModelAccount | SharedModelAccount;
type UpdateAccount = (
  connection: string | undefined,
  update: (account: Account) => Account | null,
) => void;

function DeviceCode({
  challenge,
  onCancel,
  disabled,
}: {
  challenge: ModelAccountChallenge;
  onCancel: () => void;
  disabled: boolean;
}) {
  const [feedback, setFeedback] = useState("");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(challenge.user_code);
      setFeedback("Copied");
    } catch {
      setFeedback("Copy the code manually.");
    }
  };
  return (
    <div className="space-y-2 border-t pt-3">
      <p className="text-sm text-muted-foreground">
        Copy the code, then enter it on the OpenAI sign-in page.
      </p>
      <div className="flex flex-wrap items-center gap-2 rounded-xl border bg-muted/50 py-1 ps-3 pe-1">
        <code
          dir="ltr"
          className="min-w-0 flex-[1_1_6rem] select-all font-mono text-lg font-semibold wrap-anywhere"
        >
          {challenge.user_code}
        </code>
        <Button
          variant="outline"
          className="h-auto min-h-11 max-w-full gap-2 whitespace-normal"
          onClick={() => void copy()}
        >
          <Copy className="size-4 shrink-0" aria-hidden="true" /> Copy code
        </Button>
      </div>
      <Button
        asChild
        className="h-auto min-h-11 w-full gap-2 rounded-xl bg-primary px-3 whitespace-normal text-primary-foreground hover:bg-primary/90"
      >
        <ConnectionsExternalLink url={challenge.verification_url}>
          Open OpenAI sign-in{" "}
          <ExternalLink className="size-4 shrink-0" aria-hidden="true" />
        </ConnectionsExternalLink>
      </Button>
      <div className="flex flex-wrap items-center justify-between gap-x-2">
        <p role="status" className="text-sm text-muted-foreground">
          Waiting for sign-in… {feedback}
        </p>
        <Button
          variant="ghost"
          className="min-h-11"
          disabled={disabled}
          onClick={onCancel}
        >
          Cancel
        </Button>
      </div>
    </div>
  );
}

export const personalModelsPath = "/api/connections/model-accounts";

export function useModelAccounts(
  send: typeof requestConnection,
  path = personalModelsPath,
) {
  const [accounts, setAccounts] = useState<Account[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [loading, setLoading] = useState(true);
  const reload = () => {
    setError(null);
    setLoading(true);
    setRetry((value) => value + 1);
  };

  const updateAccount = useCallback<UpdateAccount>((connection, update) => {
    setAccounts((current) =>
      current.flatMap((account) => {
        const next =
          account.connection === connection ? update(account) : account;
        return next ? [next] : [];
      }),
    );
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    void send<ModelAccountsResponse<Account>>(path, signal).then(
      (response) => {
        if (!signal.aborted) {
          setAccounts(response.accounts);
          setLoading(false);
        }
      },
      (cause) => {
        if (!signal.aborted) {
          setError(errorText(cause, "Could not check the model account."));
          setLoading(false);
        }
      },
    );
    return () => controller.abort();
  }, [path, retry, send]);

  return { accounts, updateAccount, error, loading, reload };
}

export function ModelAccountsPanel({
  state,
  send,
  path = personalModelsPath,
  shared = false,
}: {
  state: ReturnType<typeof useModelAccounts>;
  send: typeof requestConnection;
  path?: string;
  shared?: boolean;
}) {
  const { embedded } = useConnectionsHost();
  const { accounts, updateAccount, error, loading, reload } = state;
  const sectionId = shared ? "shared-model-connections" : "model-accounts";
  const [usage, setUsage] = useState<
    ModelAccountUsage[] | "loading" | "error" | null
  >(null);
  const usageRequest = useRef<AbortController | null>(null);
  const visible = accounts.length > 0;
  const named = accounts.some((account) => account.connection);
  const canShowUsage =
    !shared && accounts.some((account) => account.models.length > 0);
  const clearUsage = useCallback(() => {
    usageRequest.current?.abort();
    setUsage(null);
  }, []);

  // This read scans retained session reports, so only fetch them on demand.
  async function showUsage() {
    usageRequest.current?.abort();
    const controller = new AbortController();
    usageRequest.current = controller;
    setUsage("loading");
    try {
      const result = await send<ModelAccountUsage[]>(
        `${path}/codex/usage`,
        controller.signal,
      );
      if (!controller.signal.aborted) setUsage(result);
    } catch {
      if (!controller.signal.aborted) setUsage("error");
    }
  }

  useEffect(() => () => usageRequest.current?.abort(), []);

  useEffect(() => {
    if (!embedded && visible && window.location.hash === `#${sectionId}`)
      document.getElementById(sectionId)?.scrollIntoView();
  }, [embedded, sectionId, visible]);

  if (error)
    return (
      <Alert variant="destructive">
        <AlertDescription>{error}</AlertDescription>
        <Button variant="outline" size="sm" className="mt-3" onClick={reload}>
          Retry status
        </Button>
      </Alert>
    );
  if (!visible)
    return embedded ? (
      <p
        role="status"
        className="rounded-2xl border bg-card p-4 text-sm text-muted-foreground"
      >
        {loading
          ? "Checking model accounts…"
          : "No personal model accounts are available on this server."}
      </p>
    ) : null;
  const showUsageButton = canShowUsage && (embedded || !Array.isArray(usage));
  return (
    <section
      id={sectionId}
      className="@container min-w-0 space-y-4"
      aria-labelledby={embedded ? undefined : `${sectionId}-heading`}
    >
      {(!embedded || showUsageButton) && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          {!embedded && (
            <h2
              id={`${sectionId}-heading`}
              className="text-lg font-semibold tracking-tight"
            >
              {shared ? "Shared Model Connections" : "Model accounts"}
            </h2>
          )}
          {showUsageButton && (
            <Button
              variant="outline"
              className="ms-auto min-h-11"
              disabled={usage === "loading"}
              onClick={() => void showUsage()}
            >
              {usage === "loading"
                ? "Loading usage…"
                : Array.isArray(usage)
                  ? "Refresh usage"
                  : "Show usage"}
            </Button>
          )}
        </div>
      )}
      {canShowUsage && usage === "error" && (
        <p role="alert" className="text-sm text-muted-foreground">
          Could not load usage.
        </p>
      )}
      {shared && (
        <Alert>
          <AlertDescription>
            Requests from users and agents using shared Codex models (
            <code>auth_scope: shared</code>, the default) consume the active
            ChatGPT account’s Codex plan limits. Models with{" "}
            <code>auth_scope: user</code> use only each user’s personal
            connection.
          </AlertDescription>
        </Alert>
      )}
      <div
        className={
          accounts.length > 1
            ? "grid items-start gap-4 @2xl:grid-cols-2"
            : undefined
        }
      >
        {accounts.map((account) => (
          <ModelAccountRow
            key={account.connection ?? "default"}
            account={account}
            named={named}
            path={path}
            shared={shared}
            send={send}
            usage={
              account.models.length > 0 && Array.isArray(usage)
                ? usage.find(
                    (reading) =>
                      reading.connection === (account.connection ?? null),
                  )
                : undefined
            }
            updateAccount={updateAccount}
            onInvalidateUsage={clearUsage}
          />
        ))}
      </div>
    </section>
  );
}

function ModelAccountRow({
  account,
  named,
  path,
  shared,
  send,
  usage,
  updateAccount,
  onInvalidateUsage,
}: {
  account: Account;
  named: boolean;
  path: string;
  shared: boolean;
  send: typeof requestConnection;
  usage?: ModelAccountUsage;
  updateAccount: UpdateAccount;
  onInvalidateUsage: () => void;
}) {
  const { embedded } = useConnectionsHost();
  const { connection } = account;
  const headingId = useId();
  const [busy, setBusy] = useState<Action | null>(null);
  const [refresh, setRefresh] = useState(false);
  const [error, setError] = useState<{
    retryStatus: boolean;
    message: string;
  } | null>(null);
  const [confirm, setConfirm] = useState(false);
  const request = useRef<AbortController | null>(null);
  const challenge = account.challenge;
  const pending = challenge?.status === "pending" ? challenge : null;

  async function run(action: Action) {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    setError(null);
    setBusy(action);
    try {
      const endpoint = `${path}/codex/${connection ? `${encodeURIComponent(connection)}/` : ""}${action}`;
      if (action === "connect") {
        const next = await send<ModelAccountChallenge>(
          endpoint,
          signal,
          "POST",
          {},
          { unavailableDetail: true },
        );
        if (!signal.aborted)
          updateAccount(connection, (current) => ({
            ...current,
            challenge: next,
          }));
      } else {
        await send<void>(endpoint, signal, "POST");
        if (signal.aborted) return;
        // The mutation succeeded even if its status read fails.
        updateAccount(connection, (current) => ({
          ...current,
          challenge: null,
          ...(action === "disconnect" && {
            connected: false,
            has_credentials: false,
            plan_type: null,
          }),
        }));
        if (!shared) onInvalidateUsage();
        setRefresh(true);
      }
    } catch (cause) {
      if (!signal.aborted)
        setError({
          retryStatus: false,
          message: errorText(cause, `Could not ${action} the model account.`),
        });
    } finally {
      if (!signal.aborted) setBusy(null);
    }
  }

  useEffect(() => () => request.current?.abort(), []);

  const retryStatus = error?.retryStatus ?? false;
  useEffect(() => {
    if (busy || (!refresh && !pending)) return;
    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    async function readStatus() {
      try {
        const { accounts } = await send<ModelAccountsResponse<Account>>(
          path,
          signal,
        );
        if (signal.aborted) return;
        const next = accounts.find((row) => row.connection === connection);
        // A whole-list response can be stale for a sibling with a concurrent action. Only update this row.
        updateAccount(connection, () => next ?? null);
        if (pending && next?.challenge?.status !== "pending" && !shared)
          onInvalidateUsage();
      } catch (cause) {
        if (!signal.aborted)
          setError({
            retryStatus: true,
            message: errorText(cause, "Could not check the model account."),
          });
      } finally {
        if (!signal.aborted) setRefresh(false);
      }
    }
    // The server snapshot decides whether sign-in completed or expired.
    let poll: number | undefined;
    if (refresh) void readStatus();
    else if (!retryStatus)
      poll = window.setTimeout(() => void readStatus(), 2500);
    return () => {
      window.clearTimeout(poll);
      controller.abort();
    };
  }, [
    busy,
    connection,
    onInvalidateUsage,
    path,
    pending,
    refresh,
    retryStatus,
    send,
    shared,
    updateAccount,
  ]);

  const message =
    error?.message ??
    (challenge?.status === "expired"
      ? expired
      : challenge?.status === "failed"
        ? (challenge.error ?? "Codex sign-in did not complete. Try again.")
        : null);
  const buttonProps = {
    variant: "outline" as const,
    size: "sm" as const,
    className: "h-auto min-h-11 whitespace-normal",
    disabled: busy !== null || refresh,
  };
  const alert = message && (
    <Alert variant="destructive">
      <AlertDescription>{message}</AlertDescription>
      {retryStatus && (
        <Button
          {...buttonProps}
          className={`mt-3 ${buttonProps.className}`}
          onClick={() => {
            setError(null);
            setRefresh(true);
          }}
        >
          Retry status
        </Button>
      )}
    </Alert>
  );
  const { connected, has_credentials, plan_type, display_name, models } =
    account;
  const displayName =
    named && !connection ? `${display_name} · default` : display_name;
  const configured = models.length > 0;
  const canDisconnect = connected || has_credentials;
  const usingHost =
    "host_fallback_connected" in account &&
    !has_credentials &&
    account.host_fallback_connected;
  const sharedUnusable = shared && has_credentials && !connected;
  const plan = connected
    ? plan_type
    : usingHost
      ? account.host_fallback_plan_type
      : null;
  const status = connected
    ? shared
      ? "Connected (Dashboard-managed)"
      : "Connected"
    : has_credentials
      ? sharedUnusable
        ? "Stored dashboard login needs attention"
        : "Needs reconnect"
      : usingHost
        ? "Using host CLI login"
        : "Not connected";
  const connectLabel =
    busy === "connect"
      ? "Connecting…"
      : canDisconnect
        ? "Reconnect"
        : "Connect Codex";
  const canConnect = !pending && (configured || shared);
  const showActions = embedded || canConnect || canDisconnect;
  const Heading = embedded ? "h2" : "h3";
  return (
    <>
      <Card
        role="group"
        aria-labelledby={headingId}
        className={`min-w-0 rounded-2xl ${pending ? "ring-1 ring-inset ring-primary/25" : ""}`}
      >
        <CardContent className="space-y-3 pt-4 wrap-anywhere">
          <div className="flex items-start gap-3">
            <ConnectionIcon names={[display_name]} iconName="TbBrandOpenai" />
            <div className="min-w-0">
              <Heading id={headingId} className="font-semibold leading-snug">
                {displayName}
              </Heading>
              <p className="text-sm text-muted-foreground">
                {configured
                  ? `Models: ${models.join(", ")}`
                  : shared
                    ? "No configured models use this shared connection yet."
                    : "No models currently configured"}
              </p>
            </div>
          </div>
          <StatusLabel tone={connected || usingHost ? "set" : "unset"}>
            {status}
            {plan ? ` · ${plan}` : ""}
          </StatusLabel>
          {alert}
          {sharedUnusable && (
            <Alert variant="destructive">
              <AlertDescription>
                The saved dashboard login is unusable (for example, unreadable
                or expired) and blocks host fallback. Reconnect or disconnect
                it.
              </AlertDescription>
            </Alert>
          )}
          {usingHost && (
            <p className="text-sm text-muted-foreground">
              Using <code>CODEX_HOME</code> or <code>~/.codex</code> on the
              server. Connect Codex to override it with a dashboard-managed
              login.
            </p>
          )}
          {pending && (
            <DeviceCode
              key={pending.login_id}
              challenge={pending}
              disabled={buttonProps.disabled}
              onCancel={() => void run("cancel")}
            />
          )}
          {usage && <ConnectionUsage usage={usage} connected={connected} />}
          {showActions && (
            <div className="flex flex-wrap items-center gap-2 border-t pt-3">
              {canConnect && (
                <Button {...buttonProps} onClick={() => void run("connect")}>
                  {connectLabel}
                </Button>
              )}
              {embedded && (
                <Button
                  {...buttonProps}
                  onClick={() => {
                    setError(null);
                    setRefresh(true);
                  }}
                >
                  {refresh ? "Refreshing…" : "Refresh status"}
                </Button>
              )}
              {canDisconnect && (
                <Button {...buttonProps} onClick={() => setConfirm(true)}>
                  Disconnect
                </Button>
              )}
            </div>
          )}
        </CardContent>
      </Card>
      <ConfirmDialog
        open={confirm}
        title={`Disconnect ${displayName}?`}
        description={
          shared
            ? "Only MindRoom’s dashboard-managed login will be removed. Host CLI files (CODEX_HOME or ~/.codex) are never modified. If a host CLI login exists, it will become active again."
            : "MindRoom will delete your saved ChatGPT sign-in."
        }
        confirmLabel="Disconnect"
        onCancel={() => setConfirm(false)}
        onConfirm={() => {
          setConfirm(false);
          void run("disconnect");
        }}
      />
    </>
  );
}
