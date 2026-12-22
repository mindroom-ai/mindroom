import { Fragment, useEffect, useState } from "react";
import type { ModelAccountAllowance, ModelAccountUsage } from "./types.js";
import styles from "./ConnectionUsage.module.css";

const allowanceTime = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
  timeStyle: "short",
});
const allowancePercent = new Intl.NumberFormat(undefined, {
  style: "percent",
  maximumFractionDigits: 1,
});

export function ConnectionUsage({
  allowance,
  usage,
  showMissing,
  checkingAllowance,
}: {
  allowance?: ModelAccountAllowance;
  usage?: ModelAccountUsage;
  showMissing: boolean;
  checkingAllowance: boolean;
}) {
  const observed = allowance?.limits_observed_at;
  const [now, setNow] = useState(Date.now);
  const windows = (allowance?.windows ?? []).flatMap((reading) => {
    const reset = Date.parse(reading.resets_at ?? "");
    return reset > now ? [{ ...reading, reset }] : [];
  });
  const nextReset = Math.min(...windows.map(({ reset }) => reset));
  useEffect(() => {
    if (!observed || !Number.isFinite(nextReset)) return;
    // Browser timeouts have a signed 32-bit delay; recheck long windows before that cap.
    const delay = Math.min(Math.max(nextReset - Date.now(), 0), 2 ** 31 - 1);
    const timer = window.setTimeout(() => setNow(Date.now()), delay);
    return () => window.clearTimeout(timer);
  }, [nextReset, now, observed]);
  const tokens = usage?.reported_tokens_7d;
  return (
    <>
      {observed && windows.length ? (
        <div
          role="group"
          aria-label="ChatGPT allowance"
          className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-x-2 gap-y-1 text-xs text-muted-foreground"
        >
          {windows.map((reading, index) => {
            const { label, remaining_percent, resets_at, reset } = reading;
            const remaining = `${allowancePercent.format(
              remaining_percent / 100,
            )} left`;
            return (
              <Fragment key={`${label}-${index}`}>
                <span aria-hidden="true">{label.replace(/ window$/i, "")}</span>
                <progress
                  className={`${styles.progress} text-primary`}
                  aria-label={label}
                  aria-valuetext={remaining}
                  max={100}
                  value={remaining_percent}
                />
                <strong
                  aria-hidden="true"
                  className="text-foreground tabular-nums"
                >
                  {remaining}
                </strong>
                <p className="col-span-full">
                  Resets{" "}
                  <time dateTime={resets_at ?? undefined}>
                    {allowanceTime.format(reset)}
                  </time>
                </p>
              </Fragment>
            );
          })}
          <p className="col-span-full">
            Last reported{" "}
            <time dateTime={observed}>
              {allowanceTime.format(new Date(observed))}
            </time>
            {allowance?.stale && " · Stale"}
          </p>
        </div>
      ) : checkingAllowance ? (
        <p role="status" className="text-xs text-muted-foreground">
          Checking allowance…
        </p>
      ) : allowance && showMissing ? (
        <p className="text-xs text-muted-foreground">
          No active allowance reading.
        </p>
      ) : null}
      {usage && (
        <div className="space-y-1 border-t pt-3 text-sm text-muted-foreground">
          <p className="flex flex-wrap items-baseline justify-between gap-x-2">
            MindRoom usage · last 7 days:{" "}
            {tokens == null ? (
              <span>
                {usage.incomplete
                  ? "Unavailable"
                  : "No attributed token reports"}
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
          {usage.incomplete && (
            <p className="text-xs">Some usage reports could not be read.</p>
          )}
        </div>
      )}
    </>
  );
}
