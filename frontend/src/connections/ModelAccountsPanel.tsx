import { useCallback, useEffect, useRef, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { useConnectionsHost } from "./connectionsHost";
import {
  ModelAccountRow,
  type Account,
  type UpdateAccount,
} from "./ModelAccountRow";
import { errorText, type requestConnection } from "./request";
import type { ModelAccountsResponse, ModelAccountUsage } from "./types";

export const personalModelsPath = "/api/connections/model-accounts";

function usageFor(readings: ModelAccountUsage[], connection?: string) {
  return readings.find(
    (reading) => reading.connection === (connection ?? null),
  );
}

export function useModelAccounts(
  transport?: typeof requestConnection,
  path = personalModelsPath,
) {
  const { request } = useConnectionsHost();
  const send = transport ?? request;
  const [accounts, setAccounts] = useState<Account[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [loading, setLoading] = useState(true);
  const reload = useCallback(() => {
    setError(null);
    setLoading(true);
    setRetry((value) => value + 1);
  }, []);
  const visited = useRef(false);
  const enter = useCallback(() => {
    // The workspace keeps this list even when the rows abort on section exit.
    if (visited.current) reload();
    visited.current = true;
  }, [reload]);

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

  return { accounts, updateAccount, error, loading, reload, send, path, enter };
}

export function ModelAccountsPanel({
  state,
  shared = false,
}: {
  state: ReturnType<typeof useModelAccounts>;
  shared?: boolean;
}) {
  const { accounts, updateAccount, error, loading, reload, send, path, enter } =
    state;
  const [entered, setEntered] = useState(false);
  useEffect(() => {
    if (shared) return;
    enter();
    setEntered(true);
  }, [enter, shared]);
  const sectionId = shared ? "shared-model-connections" : "model-accounts";
  const [usage, setUsage] = useState<
    ModelAccountUsage[] | "loading" | "error" | null
  >(null);
  const usageRequest = useRef<AbortController | null>(null);
  // Don't mount cached rows before enter() can start a re-entry reload.
  const checking = loading || (!shared && !entered);
  const visible = !checking && accounts.length > 0;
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
      if (controller.signal.aborted) return;
      for (const { connection, allowance } of accounts) {
        if (!allowance) continue;
        const reading = usageFor(result, connection);
        const observedAt = reading?.limits_observed_at;
        if (
          observedAt &&
          allowance.limits_observed_at &&
          Date.parse(observedAt) < Date.parse(allowance.limits_observed_at)
        )
          continue;
        // Only replace (or clear) the allowance this request started with.
        updateAccount(connection, (account) =>
          account.allowance === allowance
            ? {
                ...account,
                allowance: reading ?? {
                  windows: [],
                  limits_observed_at: null,
                },
              }
            : account,
        );
      }
      setUsage(result);
    } catch {
      if (!controller.signal.aborted) setUsage("error");
    }
  }

  useEffect(() => () => usageRequest.current?.abort(), []);

  useEffect(() => {
    if (shared && visible && window.location.hash === `#${sectionId}`)
      document.getElementById(sectionId)?.scrollIntoView();
  }, [shared, sectionId, visible]);

  if (error && !checking)
    return (
      <Alert variant="destructive">
        <AlertDescription>{error}</AlertDescription>
        <Button variant="outline" size="sm" className="mt-3" onClick={reload}>
          Retry status
        </Button>
      </Alert>
    );
  if (!visible)
    return shared ? null : (
      <p
        role="status"
        className="rounded-2xl border bg-card p-4 text-sm text-muted-foreground"
      >
        {checking
          ? "Checking model accounts…"
          : "No personal model accounts are available on this server."}
      </p>
    );
  return (
    <section
      id={sectionId}
      className="@container min-w-0 space-y-4"
      aria-labelledby={!shared ? undefined : `${sectionId}-heading`}
    >
      {(shared || canShowUsage) && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          {shared && (
            <h2
              id={`${sectionId}-heading`}
              className="text-lg font-semibold tracking-tight"
            >
              Shared Model Connections
            </h2>
          )}
          {canShowUsage && (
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
                ? usageFor(usage, account.connection)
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
