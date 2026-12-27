import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { ConfirmDialog } from "./ConfirmDialog";
import { ConnectionIcon } from "./ConnectionIcon";
import { useConnectionsHost } from "./connectionsHost";
import { DeviceCode, type DeviceCodeText } from "./DeviceCode";
import { safeExternalLink } from "./externalLink";
import { errorText, HttpStatusError } from "./request";
import {
  replaceDeviceLoginRequest,
  useDeviceLoginStatus,
} from "./useDeviceLoginStatus";

export type MatrixAccountStatus = {
  available: boolean;
  reason: string | null;
  state: "disconnected" | "pending" | "connected" | "reconnect";
  user_id: string | null;
  challenge: {
    verification_uri: string;
    verification_uri_complete: string | null;
    user_code: string;
    expires_at: string;
  } | null;
  error: string | null;
};

const defaultText = {
  title: "Connect my Matrix account",
  accountTitle: "Matrix account",
  description:
    "Agents with the Matrix tool can read and send messages as you when you ask them.",
  unavailable: "Matrix sign-in is not available on this server.",
  checkFailed: "Could not check your Matrix connection.",
  updateFailed: "Could not update your Matrix connection.",
  connect: "Connect",
  reconnect: "Reconnect",
  expired: "Your Matrix sign-in expired.",
  disconnect: "Disconnect",
  disconnectTitle: "Disconnect your Matrix account?",
  disconnectDescription: "MindRoom will delete your saved Matrix sign-in.",
  retry: "Retry status",
  close: "Close",
  expires: "Code expires:",
  deviceCode: {
    instructions: "Copy the code, then open Matrix sign-in.",
    copy: "Copy code",
    copied: "Copied",
    copyFailed: "Copy the code manually.",
    open: "Open Matrix sign-in",
    unavailableLink: "Browser link unavailable",
    waiting: "Waiting for sign-in…",
    cancel: "Cancel",
  } satisfies DeviceCodeText,
};
export type MatrixAccountText = typeof defaultText;
export type MatrixAccountOptions = {
  text?: MatrixAccountText;
  locale?: string;
};

const path = "/api/connections/matrix-account";

export function MatrixAccount({
  text = defaultText,
  locale,
}: MatrixAccountOptions) {
  const { request: send } = useConnectionsHost();
  const heading = useId();
  // Undefined is unchecked; null means this backend does not offer the entry.
  const [account, setAccount] = useState<MatrixAccountStatus | null>();
  const [busy, setBusy] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [statusError, setStatusError] = useState<string>();
  const [mutationError, setMutationError] = useState<string>();
  const request = useRef<AbortController | null>(null);
  const pending = account?.state === "pending";
  const challenge = pending ? account.challenge : null;
  const hasLogin =
    account?.state === "connected" || account?.state === "reconnect";

  const readStatus = useCallback(
    async (signal: AbortSignal): Promise<boolean> => {
      try {
        const next = await send<MatrixAccountStatus>(path, signal);
        if (signal.aborted) return false;
        setAccount(next);
        setStatusError(undefined);
        return next.state === "pending";
      } catch (cause) {
        if (signal.aborted) return false;
        if (cause instanceof HttpStatusError && cause.status === 404) {
          setAccount(null);
          setStatusError(undefined);
          return false;
        }
        setStatusError(errorText(cause, text.checkFailed));
      }
      return false;
    },
    [send, text.checkFailed],
  );
  useDeviceLoginStatus(
    request,
    readStatus,
    busy || statusError
      ? false
      : account === undefined
        ? "now"
        : pending
          ? "poll"
          : false,
  );
  useEffect(() => () => request.current?.abort(), []);

  async function mutate(method: "POST" | "DELETE") {
    const { signal } = replaceDeviceLoginRequest(request);
    setBusy(true);
    setStatusError(undefined);
    setMutationError(undefined);
    try {
      const next = await send<MatrixAccountStatus>(
        path,
        signal,
        method,
        {},
        { unavailableDetail: true },
      );
      if (!signal.aborted) setAccount(next);
    } catch (cause) {
      if (!signal.aborted)
        setMutationError(errorText(cause, text.updateFailed));
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  }

  if (!account && !statusError) return null;
  const expires = challenge ? new Date(challenge.expires_at) : null;
  const error = statusError ?? mutationError ?? account?.error;
  const action = "h-auto min-h-11 whitespace-normal";
  return (
    <>
      <Card
        role="group"
        aria-labelledby={heading}
        className={`min-w-0 rounded-2xl ${pending ? "ring-1 ring-inset ring-primary/25" : ""}`}
      >
        <CardContent className="space-y-3 pt-4 wrap-anywhere">
          <div className="flex items-start gap-3">
            <ConnectionIcon names={["Matrix"]} iconName="chat" />
            <div className="min-w-0">
              <h2 id={heading} className="font-semibold leading-snug">
                {hasLogin ? text.accountTitle : text.title}
              </h2>
              {account?.state === "disconnected" && account.available && (
                <p className="text-sm text-muted-foreground">
                  {text.description}
                </p>
              )}
              {account?.state === "reconnect" && (
                <p className="text-sm text-muted-foreground">{text.expired}</p>
              )}
              {account?.state === "connected" && (
                <p role="status" className="text-sm text-muted-foreground">
                  <bdi>{account.user_id}</bdi>
                </p>
              )}
              {account && !account.available && account.reason !== error && (
                <p className="text-sm text-muted-foreground">
                  {account.reason ?? text.unavailable}
                </p>
              )}
            </div>
          </div>
          {error && (
            <Alert variant="destructive">
              <AlertDescription>{error}</AlertDescription>
              {statusError && (
                <Button
                  variant="outline"
                  className={`mt-3 ${action}`}
                  onClick={() => {
                    setAccount(undefined);
                    setStatusError(undefined);
                  }}
                >
                  {text.retry}
                </Button>
              )}
            </Alert>
          )}
          {challenge && (
            <DeviceCode
              key={challenge.user_code}
              code={challenge.user_code}
              url={
                safeExternalLink(challenge.verification_uri_complete) ??
                safeExternalLink(challenge.verification_uri)
              }
              expires={
                expires &&
                Number.isFinite(expires.getTime()) && (
                  <>
                    {text.expires}{" "}
                    <time dateTime={expires.toISOString()}>
                      <bdi>
                        {new Intl.DateTimeFormat(locale, {
                          dateStyle: "medium",
                          timeStyle: "short",
                        }).format(expires)}
                      </bdi>
                    </time>
                  </>
                )
              }
              text={text.deviceCode}
              disabled={busy}
              onCancel={() => void mutate("DELETE")}
            />
          )}
          {pending && !challenge && (
            <Button
              variant="ghost"
              className={action}
              disabled={busy}
              onClick={() => void mutate("DELETE")}
            >
              {text.deviceCode.cancel}
            </Button>
          )}
          {account && !pending && (account.available || hasLogin) && (
            <div className="flex flex-wrap items-center gap-2 border-t pt-3">
              {(account.state === "reconnect" ||
                account.state === "disconnected") && (
                <Button
                  variant="outline"
                  size="sm"
                  className={action}
                  disabled={busy || !account.available}
                  onClick={() => void mutate("POST")}
                >
                  {account.state === "reconnect"
                    ? text.reconnect
                    : text.connect}
                </Button>
              )}
              {hasLogin && (
                <Button
                  variant="outline"
                  size="sm"
                  className={action}
                  disabled={busy}
                  onClick={() => setConfirm(true)}
                >
                  {text.disconnect}
                </Button>
              )}
            </div>
          )}
        </CardContent>
      </Card>
      <ConfirmDialog
        open={confirm && hasLogin}
        title={text.disconnectTitle}
        description={text.disconnectDescription}
        confirmLabel={text.disconnect}
        cancelLabel={text.deviceCode.cancel}
        closeLabel={text.close}
        onCancel={() => setConfirm(false)}
        onConfirm={() => {
          setConfirm(false);
          void mutate("DELETE");
        }}
      />
    </>
  );
}
