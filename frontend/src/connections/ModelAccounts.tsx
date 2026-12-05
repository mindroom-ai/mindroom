import { useCallback, useEffect, useRef, useState } from "react";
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
type Action = "connect" | "cancel" | "disconnect" | "status";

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
  const [error, setError] = useState<string | null>(null);
  const [confirm, setConfirm] = useState(false);
  const request = useRef<AbortController | null>(null);
  const challenge = account?.challenge;
  const pending = challenge?.status === "pending" ? challenge : null;
  const visible = !!account;

  const run = useCallback(async (action: Action, poll?: AbortController) => {
    const controller = poll ?? new AbortController();
    const { signal } = controller;
    if (signal.aborted) return;
    if (!poll) {
      request.current?.abort();
      request.current = controller;
      setError(null);
      setBusy(action);
    }
    try {
      const endpoint = `${path}/codex/${action}`;
      if (action === "connect") {
        const next = await requestConnection<ModelAccountChallenge>(
          endpoint,
          signal,
          "POST",
        );
        if (!signal.aborted)
          setAccount((current) => current && { ...current, challenge: next });
        return;
      }
      if (action !== "status") {
        await requestConnection<void>(endpoint, signal, "POST");
        if (signal.aborted) return;
        // The mutation succeeded even if the following status read fails.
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
      }
      let next = await readAccount(signal);
      // The credential read can finish just before the server reports completion.
      if (
        !signal.aborted &&
        next?.challenge?.status === "completed" &&
        !next.connected
      )
        next = await readAccount(signal);
      if (!signal.aborted) setAccount(next);
    } catch (cause) {
      if (!signal.aborted)
        setError(
          errorText(cause, "Could not check or update the model account."),
        );
    } finally {
      if (!poll && !signal.aborted) setBusy(null);
    }
  }, []);

  useEffect(() => {
    void run("status");
    return () => request.current?.abort();
  }, [run]);

  useEffect(() => {
    if (!pending || busy) return;
    const controller = new AbortController();
    request.current = controller;
    // Each pending response schedules the next read, without overlapping requests.
    const poll = error
      ? undefined
      : window.setTimeout(() => void run("status", controller), 2500);
    const expiry = window.setTimeout(
      () => {
        if (controller.signal.aborted) return;
        controller.abort();
        setAccount((current) => current && { ...current, challenge: null });
        setError(expired);
      },
      pending.expires_at * 1000 - Date.now(),
    );
    return () => {
      window.clearTimeout(poll);
      window.clearTimeout(expiry);
      controller.abort();
    };
  }, [busy, error, pending, run]);

  // A notice can link here before the account list (and its anchor) exists.
  useEffect(() => {
    if (visible && window.location.hash === `#${sectionId}`)
      document.getElementById(sectionId)?.scrollIntoView();
  }, [visible]);

  const message =
    error ??
    (challenge?.status === "expired"
      ? expired
      : challenge?.status === "failed"
        ? (challenge.error ?? "Codex sign-in did not complete. Try again.")
        : null);
  const buttonProps = {
    variant: "outline" as const,
    size: "sm" as const,
    disabled: busy !== null,
  };
  const alert = message && (
    <Alert variant="destructive">
      <AlertDescription>{message}</AlertDescription>
      {error && (
        <Button
          {...buttonProps}
          className="mt-3"
          onClick={() => void run("status")}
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
