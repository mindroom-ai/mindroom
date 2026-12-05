import { useEffect, useRef, useState } from "react";
import { Copy, ExternalLink } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { ConfirmDialog } from "./ConfirmDialog";
import { ConnectionIcon } from "./ConnectionIcon";
import { errorText, requestConnection } from "./request";
import { StatusLabel } from "./ToolRow";
import type {
  ModelAccount,
  ModelAccountChallenge,
  ModelAccountsResponse,
} from "./types";

const path = "/api/connections/model-accounts";
const sectionId = "model-accounts";
const expired = "Codex sign-in expired. Try again.";
type Action = "connect" | "cancel" | "disconnect";

async function readAccount(signal: AbortSignal) {
  const { accounts } = await requestConnection<ModelAccountsResponse>(
    path,
    signal,
  );
  return accounts[0] ?? null; // Codex is the only supported model account.
}

function DeviceCode({ challenge }: { challenge: ModelAccountChallenge }) {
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
    <div className="flex flex-wrap items-center gap-2 border-t pt-3">
      <code className="select-all rounded-md bg-muted/60 px-3 py-2 font-mono text-xl font-semibold">
        {challenge.user_code}
      </code>
      <Button variant="outline" size="sm" onClick={() => void copy()}>
        <Copy className="mr-2 size-4" aria-hidden="true" /> Copy code
      </Button>
      <Button asChild variant="outline" size="sm">
        <a
          href={challenge.verification_url}
          target="_blank"
          rel="noopener noreferrer"
        >
          Open OpenAI sign-in{" "}
          <ExternalLink className="ml-2 size-4" aria-hidden="true" />
        </a>
      </Button>
      <p role="status" className="w-full text-sm text-muted-foreground">
        Waiting for sign-in… {feedback}
      </p>
    </div>
  );
}

export function ModelAccounts() {
  const [account, setAccount] = useState<ModelAccount | null>();
  const [busy, setBusy] = useState<Action | null>(null);
  const [refresh, setRefresh] = useState(true);
  const [error, setError] = useState<{
    action: Action | "status";
    message: string;
  } | null>(null);
  const [confirm, setConfirm] = useState(false);
  const request = useRef<AbortController | null>(null);
  const challenge = account?.challenge;
  const pending = challenge?.status === "pending" ? challenge : null;
  const visible = !!account;

  async function run(action: Action) {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    setError(null);
    setBusy(action);
    try {
      const endpoint = `${path}/codex/${action}`;
      if (action === "connect") {
        const next = await requestConnection<ModelAccountChallenge>(
          endpoint,
          signal,
          "POST",
          {},
          { unavailableDetail: true },
        );
        if (!signal.aborted)
          setAccount((current) => current && { ...current, challenge: next });
      } else {
        await requestConnection<void>(endpoint, signal, "POST");
        if (signal.aborted) return;
        // The mutation succeeded even if its status read fails.
        setAccount(
          (current) =>
            current && {
              ...current,
              challenge: null,
              ...(action === "disconnect" && {
                connected: false,
                plan_type: null,
              }),
            },
        );
        setRefresh(true);
      }
    } catch (cause) {
      if (!signal.aborted)
        setError({
          action,
          message: errorText(cause, `Could not ${action} the model account.`),
        });
    } finally {
      if (!signal.aborted) setBusy(null);
    }
  }

  useEffect(() => () => request.current?.abort(), []);

  const statusFailed = error?.action === "status";
  useEffect(() => {
    if (busy || (!refresh && !pending)) return;
    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    async function readStatus() {
      try {
        const next = await readAccount(signal);
        if (!signal.aborted) setAccount(next);
      } catch (cause) {
        if (!signal.aborted)
          setError({
            action: "status",
            message: errorText(cause, "Could not check the model account."),
          });
      } finally {
        if (!signal.aborted) setRefresh(false);
      }
    }
    // One owner for every status read. A pending snapshot schedules the next poll.
    let poll: number | undefined;
    if (refresh) void readStatus();
    else if (!statusFailed)
      poll = window.setTimeout(() => void readStatus(), 2500);
    const expiry =
      pending &&
      window.setTimeout(
        () => {
          if (signal.aborted) return;
          controller.abort();
          setAccount((current) => current && { ...current, challenge: null });
          setError({ action: "connect", message: expired });
          setRefresh(false);
        },
        pending.expires_at * 1000 - Date.now(),
      );
    return () => {
      window.clearTimeout(poll);
      window.clearTimeout(expiry ?? undefined);
      controller.abort();
    };
  }, [busy, pending, refresh, statusFailed]);

  // A notice can link here before the account list (and its anchor) exists.
  useEffect(() => {
    if (visible && window.location.hash === `#${sectionId}`)
      document.getElementById(sectionId)?.scrollIntoView();
  }, [visible]);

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
    disabled: busy !== null || refresh,
  };
  const alert = message && (
    <Alert variant="destructive">
      <AlertDescription>{message}</AlertDescription>
      {statusFailed && (
        <Button
          {...buttonProps}
          className="mt-3"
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
  if (!account) return account === undefined ? alert || null : null;
  const { connected, plan_type, display_name, cli_available, models } = account;
  const connectLabel =
    busy === "connect"
      ? "Connecting…"
      : connected
        ? "Reconnect"
        : "Connect Codex";
  return (
    <section
      id={sectionId}
      className="space-y-4"
      aria-labelledby="model-accounts-heading"
    >
      <h2
        id="model-accounts-heading"
        className="text-lg font-semibold tracking-tight"
      >
        Model accounts
      </h2>
      {alert}
      <Card>
        <CardContent className="space-y-3 pt-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <ConnectionIcon names={[display_name]} iconName="TbBrandOpenai" />
              <div className="min-w-0">
                <h3 className="font-medium">{display_name}</h3>
                <p className="text-sm text-muted-foreground">
                  Models: {models.join(", ")}
                </p>
                <StatusLabel tone={connected ? "set" : "unset"}>
                  {connected
                    ? `Connected${plan_type ? ` · ${plan_type}` : ""}`
                    : "Not connected"}
                </StatusLabel>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {(pending || cli_available) && (
                <Button
                  {...buttonProps}
                  variant={pending ? "ghost" : "outline"}
                  onClick={() => void run(pending ? "cancel" : "connect")}
                >
                  {pending ? "Cancel" : connectLabel}
                </Button>
              )}
              {connected && (
                <Button {...buttonProps} onClick={() => setConfirm(true)}>
                  Disconnect
                </Button>
              )}
            </div>
          </div>
          {!cli_available && (
            <p className="text-sm text-muted-foreground">
              The Codex CLI is not installed on this server, so it cannot start
              a sign-in.
            </p>
          )}
          {pending && <DeviceCode key={pending.login_id} challenge={pending} />}
        </CardContent>
      </Card>
      <ConfirmDialog
        open={confirm}
        title={`Disconnect ${display_name}?`}
        description="MindRoom will stop using your ChatGPT account for these models. You can reconnect it at any time."
        confirmLabel="Disconnect"
        onCancel={() => setConfirm(false)}
        onConfirm={() => {
          setConfirm(false);
          void run("disconnect");
        }}
      />
    </section>
  );
}
