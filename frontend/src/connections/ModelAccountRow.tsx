import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { ConfirmDialog } from "./ConfirmDialog";
import { ConnectionIcon } from "./ConnectionIcon";
import { ConnectionUsage } from "./ConnectionUsage";
import { DeviceCode } from "./DeviceCode";
import {
  replaceDeviceLoginRequest,
  useDeviceLoginStatus,
} from "./useDeviceLoginStatus";
import { errorText, HttpStatusError, type requestConnection } from "./request";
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
type Refresh = false | "status" | "manual";
export type Account = ModelAccount | SharedModelAccount;
export type UpdateAccount = (
  connection: string | undefined,
  update: (account: Account) => Account | null,
) => void;

function refreshUnavailable(cause: unknown) {
  return cause instanceof HttpStatusError && [404, 405].includes(cause.status);
}

export function ModelAccountRow({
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
  const {
    connection,
    connected,
    has_credentials,
    plan_type,
    display_name,
    models,
  } = account;
  const configured = models.length > 0;
  const codexPath = `${path}/codex${connection ? `/${encodeURIComponent(connection)}` : ""}`;
  const headingId = useId();
  const [busy, setBusy] = useState<Action | null>(null);
  const [refresh, setRefresh] = useState<Refresh>(false);
  const [checkingAllowance, setCheckingAllowance] = useState(false);
  const [completedLogin, setCompletedLogin] = useState<string>();
  const [error, setError] = useState<{
    retryStatus: boolean;
    message: string;
  } | null>(null);
  const [confirm, setConfirm] = useState(false);
  const request = useRef<AbortController | null>(null);
  const allowanceRequest = useRef<AbortController | null>(null);
  const challenge = account.challenge;
  const pending = challenge?.status === "pending" ? challenge : null;

  function stopAllowanceCheck() {
    allowanceRequest.current?.abort();
    setCheckingAllowance(false);
  }

  async function run(action: Action) {
    stopAllowanceCheck();
    const { signal } = replaceDeviceLoginRequest(request);
    setError(null);
    setBusy(action);
    try {
      const endpoint = `${codexPath}/${action}`;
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
        setRefresh("status");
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

  // Pending sign-in suppresses an entry check, but clearing it on Cancel must not trigger one.
  const signInPending = pending !== null;
  const pendingRef = useRef(signInPending);
  useEffect(() => {
    pendingRef.current = signInPending;
  }, [signInPending]);

  useEffect(() => {
    if (shared || !connected || !configured || pendingRef.current) return;
    const controller = new AbortController();
    allowanceRequest.current = controller;
    const { signal } = controller;
    setCheckingAllowance(true);
    void send<ModelAccount | undefined>(
      `${codexPath}/refresh`,
      signal,
      "POST",
      { force: false },
    )
      .then((next) => {
        if (signal.aborted) return;
        if (!next?.connected) onInvalidateUsage();
        updateAccount(connection, () => next ?? null);
      })
      .catch((cause) => {
        if (!signal.aborted && !refreshUnavailable(cause))
          setError({
            retryStatus: true,
            message: errorText(cause, "Could not check the model account."),
          });
      })
      .finally(() => {
        if (!signal.aborted) setCheckingAllowance(false);
      });
    return () => {
      controller.abort();
      setCheckingAllowance(false);
    };
  }, [
    shared,
    connected,
    configured,
    completedLogin,
    codexPath,
    connection,
    send,
    onInvalidateUsage,
    updateAccount,
  ]);

  const retryStatus = error?.retryStatus ?? false;
  const pendingId = pending?.login_id;
  const readStatus = useCallback(
    async (signal: AbortSignal): Promise<boolean> => {
      async function fetchStatus() {
        if (!shared && refresh === "manual") {
          try {
            return await send<ModelAccount | undefined>(
              `${codexPath}/refresh`,
              signal,
              "POST",
              {
                force: true,
              },
            );
          } catch (cause) {
            if (!refreshUnavailable(cause)) throw cause;
          }
        }
        if (signal.aborted) return;
        const { accounts } = await send<ModelAccountsResponse<Account>>(
          path,
          signal,
        );
        return accounts.find((row) => row.connection === connection);
      }
      try {
        const next = await fetchStatus();
        if (signal.aborted) return false;
        // A whole-list response can be stale for a sibling with a concurrent action. Only update this row.
        updateAccount(connection, () => next ?? null);
        const settledLogin =
          !refresh && next?.challenge?.status !== "pending"
            ? pendingId
            : undefined;
        // A manual refresh can see a different login with identical status.
        if (!shared && (refresh === "manual" || settledLogin)) {
          onInvalidateUsage();
          // The server may have dropped the terminal challenge while the tab was suspended.
          if (
            settledLogin &&
            next?.connected &&
            (!next.challenge || next.challenge.status === "completed")
          )
            setCompletedLogin(settledLogin);
        }
        return next?.challenge?.status === "pending";
      } catch (cause) {
        if (!signal.aborted)
          setError({
            retryStatus: true,
            message: errorText(cause, "Could not check the model account."),
          });
      } finally {
        if (!signal.aborted) setRefresh(false);
      }
      return false;
    },
    [
      codexPath,
      connection,
      onInvalidateUsage,
      path,
      pendingId,
      refresh,
      send,
      shared,
      updateAccount,
    ],
  );
  // The server snapshot decides whether sign-in completed or expired.
  useDeviceLoginStatus(
    request,
    readStatus,
    !busy && (refresh ? "now" : pending && !retryStatus ? "poll" : false),
  );

  const refreshStatus = () => {
    stopAllowanceCheck();
    setError(null);
    setRefresh("manual");
  };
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
    disabled: busy !== null || !!refresh,
  };
  const alert = message && (
    <Alert variant="destructive">
      <AlertDescription>{message}</AlertDescription>
      {retryStatus && (
        <Button
          {...buttonProps}
          className={`mt-3 ${buttonProps.className}`}
          onClick={refreshStatus}
        >
          Retry status
        </Button>
      )}
    </Alert>
  );
  const displayName =
    named && !connection ? `${display_name} · default` : display_name;
  const allowance =
    connected && configured ? (account.allowance ?? usage) : undefined;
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
  const showActions = !shared || canConnect || canDisconnect;
  const Heading = shared ? "h3" : "h2";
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
          {!shared && (usage || allowance || checkingAllowance) && (
            <ConnectionUsage
              allowance={allowance}
              usage={usage}
              showMissing={account.allowance !== undefined}
              checkingAllowance={checkingAllowance}
            />
          )}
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
              code={pending.user_code}
              url={pending.verification_url}
              disabled={buttonProps.disabled}
              onCancel={() => void run("cancel")}
            />
          )}
          {showActions && (
            <div className="flex flex-wrap items-center gap-2 border-t pt-3">
              {canConnect && (
                <Button {...buttonProps} onClick={() => void run("connect")}>
                  {connectLabel}
                </Button>
              )}
              {!shared && (
                <Button {...buttonProps} onClick={refreshStatus}>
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
