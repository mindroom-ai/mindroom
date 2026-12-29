let signedInUser: string | null = null;

/** Remember the Matrix ID the portal rendered so every request can prove which account the page shows. */
export function setSignedInUser(user: string | null) {
  signedInUser = user;
}

/** The Matrix ID the portal rendered, or `null` before sign-in. */
export const getSignedInUser = () => signedInUser;

/** Replacement messages for callers outside the Connections portal. */
export interface RequestErrorMessages {
  forbidden?: string;
  notFound?: string;
  /** Show a 403 response's own `detail` when it has one, with `forbidden` as the fallback. */
  forbiddenDetail?: boolean;
  /** Show a 503 string detail for an endpoint that supplies only public messages. */
  unavailableDetail?: boolean;
  /** This action cannot be retried with the same input after a 409. */
  preconditionOnConflict?: boolean;
}

/** An unsuccessful HTTP response, with the same user-facing message as before. */
export class HttpStatusError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

/** A stale mutation precondition requires review, not retrying the same action. */
export class PreconditionFailedError extends HttpStatusError {
  constructor(message: string, status = 412) {
    super(message, status);
  }
}

// Conflicts, failed preconditions, oversized bodies, and invalid bodies explain themselves.
const USER_FACING_DETAIL_STATUSES = new Set([409, 412, 413, 422]);

/**
 * Read an error `detail` that is either a string or FastAPI's list of
 * `{loc, msg}` items; the items' `input` is never read.
 */
function detailMessage(detail: unknown): string | null {
  if (typeof detail === "string") return detail || null;
  if (!Array.isArray(detail)) return null;
  const messages = detail.flatMap((item: unknown) => {
    if (typeof item !== "object" || item === null) return [];
    const { loc, msg } = item as { loc?: unknown; msg?: unknown };
    if (typeof msg !== "string" || !msg) return [];
    const where = Array.isArray(loc)
      ? loc
          .filter(
            (part) => typeof part === "string" || typeof part === "number",
          )
          .filter((part, index) => !(index === 0 && part === "body"))
          .join(".")
      : "";
    return [where ? `${where}: ${msg}` : msg];
  });
  return messages.length ? messages.join("; ") : null;
}

/** The message of a rejection, or `fallback` when it has none. */
export function errorText(cause: unknown, fallback: string): string {
  return cause instanceof Error && cause.message ? cause.message : fallback;
}

async function readDetail(response: Response): Promise<unknown> {
  return response
    .json()
    .then((payload: { detail?: unknown }) => payload.detail)
    .catch(() => null);
}

/**
 * Send a same-origin Connections API request and parse its JSON response.
 *
 * @param path - API path to request.
 * @param signal - Abort signal for canceling the request.
 * @param method - HTTP method.
 * @param body - JSON object for POST and PUT requests, empty by default.
 * @param messages - Optional wording for 403 and 404 responses. User-facing
 * `detail` is shown for 409, 412, 413 and 422, and for 403 or 503 when
 * `forbiddenDetail` or `unavailableDetail`, respectively, is set.
 * @returns A `Promise<T>` that resolves to the parsed response payload, or
 * `undefined` for an empty `204` response.
 */
export function requestConnection<T>(
  path: string,
  signal: AbortSignal,
  method = "GET",
  body: object = {},
  messages: RequestErrorMessages = {},
  headers: Record<string, string> = {},
): Promise<T> {
  return requestSameOrigin<T>(path, signal, method, body, messages, {
    ...(signedInUser ? { "X-MindRoom-Connections-User": signedInUser } : {}),
    ...headers,
  });
}

/** Use dashboard cookies without sending the portal's signed-in user hint. */
export function requestDashboard<T>(
  path: string,
  signal: AbortSignal,
  method = "GET",
  body: object = {},
  messages: RequestErrorMessages = {},
): Promise<T> {
  return requestSameOrigin<T>(path, signal, method, body, {
    ...messages,
    forbidden: "Administrator access required.",
  });
}

/** The host owns transport authentication, origin trust, and stale-response rejection. */
export type ConnectionsRequest = <T>(
  path: string,
  init: Pick<RequestInit, "method" | "headers" | "signal"> & { body?: string },
  read: (response: Response) => Promise<T>,
) => Promise<T>;

function requestInit(
  signal: AbortSignal,
  method: string,
  body: object,
  headers: Record<string, string>,
) {
  const hasBody = method === "POST" || method === "PUT";
  return {
    method,
    signal,
    headers: {
      ...(hasBody ? { "Content-Type": "application/json" } : {}),
      ...headers,
    },
    ...(hasBody ? { body: JSON.stringify(body) } : {}),
  };
}

/** Use the same parser and conditional mutation headers, but the host's scope and transport. */
export function adaptConnectionsRequest(
  request: ConnectionsRequest,
): typeof requestConnection {
  return async <T>(
    path: string,
    signal: AbortSignal,
    method = "GET",
    body: object = {},
    messages: RequestErrorMessages = {},
    headers: Record<string, string> = {},
  ) => {
    const pathname = new URL(path, "https://connections.invalid").pathname;
    if (
      !/^\/api\/connections(?:[/?]|$)/.test(path) ||
      !/^\/api\/connections(?:\/|$)/.test(pathname)
    )
      throw new Error("Invalid Connections path.");
    return request(
      path,
      requestInit(signal, method, body, headers),
      (response) => readResponse<T>(response, messages),
    );
  };
}

export async function requestSameOrigin<T>(
  path: string,
  signal: AbortSignal,
  method = "GET",
  body: object = {},
  messages: RequestErrorMessages = {},
  headers: Record<string, string> = {},
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, {
      ...requestInit(signal, method, body, headers),
      credentials: "same-origin",
    });
  } catch {
    throw new Error("Could not reach the server. Try again.");
  }
  return readResponse<T>(response, messages);
}

async function readResponse<T>(
  response: Response,
  messages: RequestErrorMessages,
): Promise<T> {
  const { status } = response;
  if (status === 401)
    throw new HttpStatusError(
      "Your session has expired. Reload this page to sign in again.",
      status,
    );
  if (status === 403) {
    const detail = messages.forbiddenDetail ? await readDetail(response) : null;
    throw new HttpStatusError(
      (typeof detail === "string" && detail) ||
        (messages.forbidden ??
          "Connections are not available for this account."),
      status,
    );
  }
  if (status === 404 && messages.notFound)
    throw new HttpStatusError(messages.notFound, status);
  if (USER_FACING_DETAIL_STATUSES.has(status)) {
    // These messages are written for the user and never echo submitted values.
    const message = detailMessage(await readDetail(response));
    if (status === 412 || (status === 409 && messages.preconditionOnConflict))
      throw new PreconditionFailedError(
        message ?? "Could not complete the request.",
        status,
      );
    if (message) throw new HttpStatusError(message, status);
  }
  if (status === 503 && messages.unavailableDetail) {
    const detail = await readDetail(response);
    if (typeof detail === "string" && detail)
      throw new HttpStatusError(detail, status);
  }
  if (!response.ok)
    throw new HttpStatusError(
      "Could not complete the request. Try again.",
      status,
    );
  if (status === 204) return undefined as T;
  try {
    return (await response.json()) as T;
  } catch {
    throw new Error(
      "Could not read the server response. Reload this page to try again.",
    );
  }
}
