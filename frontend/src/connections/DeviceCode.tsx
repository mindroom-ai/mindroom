import { useState, type ReactNode } from "react";
import { Copy, ExternalLink } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ConnectionsExternalLink } from "./ConnectionsLink";
import { safeExternalLink } from "./externalLink";

const defaultDeviceCodeText = {
  instructions: "Copy the code, then enter it on the OpenAI sign-in page.",
  copy: "Copy code",
  copied: "Copied",
  copyFailed: "Copy the code manually.",
  waiting: "Waiting for sign-in…",
  open: "Open OpenAI sign-in",
  unavailableLink: "Browser link unavailable",
  cancel: "Cancel",
};
export type DeviceCodeText = typeof defaultDeviceCodeText;

export function DeviceCode({
  code,
  url,
  expires,
  text = defaultDeviceCodeText,
  onCancel,
  disabled,
}: {
  code: string;
  url: string | null;
  expires?: ReactNode;
  text?: DeviceCodeText;
  onCancel: () => void;
  disabled: boolean;
}) {
  const [feedback, setFeedback] = useState<"copied" | "copyFailed">();
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setFeedback("copied");
    } catch {
      setFeedback("copyFailed");
    }
  };
  const href = safeExternalLink(url);
  return (
    <div className="space-y-2 border-t pt-3">
      <p className="text-sm text-muted-foreground">{text.instructions}</p>
      <div className="flex flex-wrap items-center gap-2 rounded-xl border bg-muted/50 py-1 ps-3 pe-1">
        <code
          dir="ltr"
          className="min-w-0 flex-[1_1_6rem] select-all font-mono text-lg font-semibold wrap-anywhere"
        >
          {code}
        </code>
        <Button
          variant="outline"
          className="h-auto min-h-11 max-w-full gap-2 whitespace-normal"
          onClick={() => void copy()}
        >
          <Copy className="size-4 shrink-0" aria-hidden="true" /> {text.copy}
        </Button>
      </div>
      {href ? (
        <Button
          asChild
          className="h-auto min-h-11 w-full gap-2 rounded-xl bg-primary px-3 whitespace-normal text-primary-foreground hover:bg-primary/90"
        >
          <ConnectionsExternalLink url={href}>
            {text.open}
            <ExternalLink className="size-4 shrink-0" aria-hidden="true" />
          </ConnectionsExternalLink>
        </Button>
      ) : (
        <p className="text-sm text-muted-foreground">{text.unavailableLink}</p>
      )}
      {expires && <p className="text-sm text-muted-foreground">{expires}</p>}
      <div className="flex flex-wrap items-center justify-between gap-x-2">
        <p role="status" className="text-sm text-muted-foreground">
          {text.waiting} {feedback && text[feedback]}
        </p>
        <Button
          variant="ghost"
          className="min-h-11"
          disabled={disabled}
          onClick={onCancel}
        >
          {text.cancel}
        </Button>
      </div>
    </div>
  );
}
