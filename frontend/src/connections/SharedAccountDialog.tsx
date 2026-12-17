import { useEffect, useRef } from "react";
import { SHARED_ACCOUNT_TITLE, sharedAccountBody } from "./accountCopy";
import { ConfirmDialog } from "./ConfirmDialog";

/** Review the account audience before connecting beyond this user and agent. */
export function SharedAccountDialog({
  open,
  agent,
  provider,
  audience,
  shared = true,
  onContinue,
  onCancel,
}: {
  open: boolean;
  agent: string;
  provider: string;
  audience?: string;
  shared?: boolean;
  onContinue: () => void;
  onCancel: () => void;
}) {
  // The dialog may stay on screen a moment after Continue, so a second click must not go on again.
  const continued = useRef(false);
  useEffect(() => {
    if (open) continued.current = false;
  }, [open]);
  const doContinue = () => {
    if (continued.current) return;
    continued.current = true;
    onContinue();
  };
  return (
    <ConfirmDialog
      open={open}
      title={shared ? SHARED_ACCOUNT_TITLE : "Review who can use this account"}
      description={
        audience
          ? `Sign in to ${provider} for ${agent}. ${audience}${shared ? " For shared access, use a team account." : ""}`
          : sharedAccountBody(agent, provider)
      }
      confirmLabel="Continue"
      destructive={false}
      onCancel={onCancel}
      onConfirm={doContinue}
    />
  );
}
