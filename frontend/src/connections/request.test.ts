import { afterEach, describe, expect, it, vi } from "vitest";
import {
  adaptConnectionsRequest,
  type ConnectionsRequest,
  HttpStatusError,
  type RequestErrorMessages,
  requestConnection,
} from "./request";

const reply = (body: unknown, status: number) =>
  vi
    .mocked(fetch)
    .mockResolvedValue(new Response(JSON.stringify(body), { status }));
const request = (messages?: RequestErrorMessages) =>
  requestConnection(
    "/api/connections/egress",
    new AbortController().signal,
    "GET",
    {},
    messages,
  );

afterEach(() => vi.restoreAllMocks());

describe("requestConnection error details", () => {
  it.each([401, 403, 404, 405, 409, 412, 503])(
    "carries HTTP %i separately from its message",
    async (status) => {
      reply({}, status);
      await expect(request()).rejects.toBeInstanceOf(HttpStatusError);
      reply({}, status);
      await expect(request()).rejects.toMatchObject({ status });
    },
  );

  it.each([409, 412, 413, 422])(
    "shows the string detail of a %i",
    async (status) => {
      reply({ detail: "Something the user can act on" }, status);
      await expect(request()).rejects.toThrow("Something the user can act on");
    },
  );

  it("joins FastAPI's list shape, drops the body prefix, and never reads the input", async () => {
    reply(
      {
        detail: [
          {
            loc: ["body", "rules", 0, "host"],
            msg: "Input should be a valid string",
            input: "SECRET-INPUT",
          },
          { loc: ["body"], msg: "Field required" },
          { loc: ["query", "limit"], msg: "Input should be a valid integer" },
          { loc: [], msg: "Invalid request" },
        ],
      },
      422,
    );
    await expect(request()).rejects.toThrow(
      "rules.0.host: Input should be a valid string; Field required; query.limit: Input should be a valid integer; Invalid request",
    );
  });

  it.each([
    ["an empty string", ""],
    ["an object", { code: "x" }],
    ["a list without messages", [{ loc: ["body"] }, "text", null]],
    ["nothing", undefined],
  ])("falls back to the general message for %s", async (_name, detail) => {
    reply({ detail }, 409);
    await expect(request()).rejects.toThrow(
      "Could not complete the request. Try again.",
    );
  });

  it("falls back when the error body is not JSON", async () => {
    vi.mocked(fetch).mockResolvedValue(new Response("<html>", { status: 413 }));
    await expect(request()).rejects.toThrow(
      "Could not complete the request. Try again.",
    );
  });

  it("does not show the detail of other statuses", async () => {
    reply({ detail: "stack trace" }, 500);
    await expect(request()).rejects.toThrow(
      "Could not complete the request. Try again.",
    );
  });
});

describe("requestConnection 403 details", () => {
  const messages = { forbidden: "You may not do that." };

  it("keeps the caller's own wording by default", async () => {
    reply({ detail: "Credential management is required" }, 403);
    await expect(request(messages)).rejects.toThrow("You may not do that.");
  });

  it("shows the server's reason when asked to, with the wording as the fallback", async () => {
    reply({ detail: "Credential management is required" }, 403);
    const asked = { ...messages, forbiddenDetail: true };
    await expect(request(asked)).rejects.toThrow(
      "Credential management is required",
    );
    for (const body of [{}, { detail: "" }, { detail: [{ msg: "x" }] }]) {
      reply(body, 403);
      await expect(request(asked)).rejects.toThrow("You may not do that.");
    }
    vi.mocked(fetch).mockResolvedValue(new Response("<html>", { status: 403 }));
    await expect(request(asked)).rejects.toThrow("You may not do that.");
    reply({ detail: "Credential management is required" }, 403);
    await expect(request({ forbiddenDetail: true })).rejects.toThrow(
      "Credential management is required",
    );
    reply({}, 403);
    await expect(request({ forbiddenDetail: true })).rejects.toThrow(
      "Connections are not available for this account.",
    );
  });
});

describe("host Connections requests", () => {
  it("passes the create-only precondition and parses errors without using the browser origin", async () => {
    const signal = new AbortController().signal;
    const operations: [string, string | null, string | null | undefined][] = [];
    const transport: ConnectionsRequest = (path, init, read) => {
      operations.push([
        path,
        new Headers(init.headers).get("If-None-Match"),
        init.body,
      ]);
      return read(
        new Response(
          JSON.stringify({ detail: "That service already exists." }),
          { status: 412 },
        ),
      );
    };
    const send = adaptConnectionsRequest(transport);
    const path = "/api/connections/egress/agents/assistant/services/sample";
    await expect(
      send(path, signal, "PUT", { rules: [] }, {}, { "If-None-Match": "*" }),
    ).rejects.toThrow("That service already exists.");
    expect(operations).toEqual([[path, "*", '{"rules":[]}']]);
    expect(fetch).not.toHaveBeenCalled();
  });

  it.each([
    "/api/model-accounts",
    "//other.test/api/connections",
    "/api/connections/../admin",
    "/api/connections/%2e%2e/admin",
  ])("refuses to send %s to the selected server", async (path) => {
    const transport: ConnectionsRequest = async () => {
      throw new Error("Unexpected host request");
    };
    const send = adaptConnectionsRequest(transport);
    await expect(send(path, new AbortController().signal)).rejects.toThrow(
      "Invalid Connections path",
    );
  });
});
