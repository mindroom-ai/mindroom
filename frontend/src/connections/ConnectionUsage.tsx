import { useEffect, useState } from "react";
import type { ModelAccountUsage } from "./types";

const allowanceTime = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
  timeStyle: "short",
});
const usedPercent = new Intl.NumberFormat(undefined, {
  style: "percent",
  maximumFractionDigits: 1,
});

export function ConnectionUsage({
  usage,
  connected,
}: {
  usage: ModelAccountUsage;
  connected: boolean;
}) {
  const {
    reported_tokens_7d: tokens,
    limits_observed_at: observed,
    incomplete,
  } = usage;
  const [now, setNow] = useState(Date.now);
  const windows = usage.windows.filter(
    ({ resets_at }) => Date.parse(resets_at) > now,
  );
  const nextReset = Math.min(
    ...windows.map(({ resets_at }) => Date.parse(resets_at)),
  );
  useEffect(() => {
    if (!connected || !observed || !Number.isFinite(nextReset)) return;
    // Browser timeouts have a signed 32-bit delay; recheck long windows before that cap.
    const delay = Math.min(Math.max(nextReset - Date.now(), 0), 2 ** 31 - 1);
    const timer = window.setTimeout(() => setNow(Date.now()), delay);
    return () => window.clearTimeout(timer);
  }, [connected, nextReset, now, observed]);
  return (
    <div className="space-y-2 border-t pt-3 text-sm">
      <p className="text-muted-foreground">
        MindRoom usage · last 7 days:{" "}
        {tokens === null ? (
          incomplete ? (
            "Unavailable"
          ) : (
            "No attributed token reports"
          )
        ) : (
          <strong className="font-medium text-foreground">
            {tokens.toLocaleString()} tokens
          </strong>
        )}
      </p>
      <p className="text-xs text-muted-foreground">
        From configured agents and other visible sessions.
      </p>
      {incomplete && (
        <p className="text-xs text-muted-foreground">
          Some usage reports could not be read.
        </p>
      )}
      {connected && observed && windows.length > 0 && (
        <div className="space-y-1 rounded-md bg-muted/50 px-3 py-2">
          <p className="font-medium">
            ChatGPT allowance · last reported{" "}
            <time dateTime={observed}>
              {allowanceTime.format(new Date(observed))}
            </time>
          </p>
          {windows.map((window) => (
            <p key={window.id} className="text-muted-foreground">
              {window.label}:{" "}
              <strong className="font-semibold text-foreground">
                {usedPercent.format(window.used_percent / 100)} used
              </strong>{" "}
              · Resets{" "}
              <time dateTime={window.resets_at}>
                {allowanceTime.format(new Date(window.resets_at))}
              </time>
            </p>
          ))}
        </div>
      )}
    </div>
  );
}
