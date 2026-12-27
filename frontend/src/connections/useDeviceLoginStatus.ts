import { useEffect, type RefObject } from "react";

/** Schedule a status read without overlapping reads; the caller can request another while pending. */
export function useDeviceLoginStatus(
  requestRef: RefObject<AbortController | null>,
  readStatus: (signal: AbortSignal) => Promise<boolean>,
  mode: "now" | "poll" | false,
) {
  useEffect(() => () => requestRef.current?.abort(), [requestRef]);
  useEffect(() => {
    if (!mode) return;
    const controller = replaceDeviceLoginRequest(requestRef);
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

/** Replace any status read or mutation owned by this row. */
export function replaceDeviceLoginRequest(
  request: RefObject<AbortController | null>,
) {
  request.current?.abort();
  const controller = new AbortController();
  request.current = controller;
  return controller;
}
