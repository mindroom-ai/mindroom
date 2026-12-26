import { useEffect, type RefObject } from "react";

/** Schedule a status read without overlapping reads; the caller can request another while pending. */
export function useDeviceLoginStatus(
  requestRef: RefObject<AbortController | null>,
  readStatus: (signal: AbortSignal) => Promise<boolean | void>,
  mode: "now" | "poll" | false,
) {
  useEffect(() => {
    if (!mode) return;
    const controller = new AbortController();
    requestRef.current = controller;
    const { signal } = controller;
    let poll: number | undefined;
    async function read() {
      if (!signal.aborted && (await readStatus(signal)) && !signal.aborted)
        schedule();
    }
    function schedule() {
      poll = window.setTimeout(() => void read(), 2500);
    }
    if (mode === "now") void read();
    else schedule();
    return () => {
      window.clearTimeout(poll);
      controller.abort();
    };
  }, [mode, readStatus, requestRef]);
}
