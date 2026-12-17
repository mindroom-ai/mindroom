import { useEffect, useState } from "react";
import type { ModelAccountUsage } from "./types.js";
import styles from "./ConnectionUsage.module.css";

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
  const hasAllowance = connected && observed && windows.length > 0;
  return (
    <div className="space-y-3 border-t pt-3 text-sm">
      {hasAllowance && (
        <div className="space-y-2 text-muted-foreground">
          <p className="font-semibold text-foreground">ChatGPT allowance</p>
          <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,9rem),1fr))] gap-x-4 gap-y-2">
            {windows.map(({ id, label, used_percent, resets_at }) => {
              const used = `${usedPercent.format(used_percent / 100)} used`;
              return (
                <div key={id} className="space-y-1.5">
                  <p className="flex flex-wrap items-baseline justify-between gap-x-2 font-medium text-foreground">
                    <span>{label}:</span>{" "}
                    <strong className="tabular-nums">{used}</strong>
                  </p>
                  <progress
                    className={`${styles.progress} text-primary`}
                    aria-label={label}
                    aria-valuetext={used}
                    max={100}
                    value={used_percent}
                  />
                  <p className="text-xs">
                    Resets{" "}
                    <time dateTime={resets_at}>
                      {allowanceTime.format(new Date(resets_at))}
                    </time>
                  </p>
                </div>
              );
            })}
          </div>
          <p className="text-xs">
            Last reported{" "}
            <time dateTime={observed}>
              {allowanceTime.format(new Date(observed))}
            </time>
          </p>
        </div>
      )}
      <div
        className={`space-y-1 text-muted-foreground ${hasAllowance ? "border-t pt-3" : ""}`}
      >
        <p className="flex flex-wrap items-baseline justify-between gap-x-2">
          MindRoom usage · last 7 days:{" "}
          {tokens === null ? (
            <span>
              {incomplete ? "Unavailable" : "No attributed token reports"}
            </span>
          ) : (
            <strong className="font-semibold text-foreground tabular-nums">
              {tokens.toLocaleString()} tokens
            </strong>
          )}
        </p>
        <p className="text-xs">
          From configured agents and other visible sessions.
        </p>
        {incomplete && (
          <p className="text-xs">Some usage reports could not be read.</p>
        )}
      </div>
    </div>
  );
}
