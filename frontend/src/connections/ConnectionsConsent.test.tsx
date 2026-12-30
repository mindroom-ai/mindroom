import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { type MouseEvent, useRef } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { useConnectionsConsent } from "./ConnectionsConsent";
import type { OAuthAuthorization } from "./oauthPopup";
import { adaptConnectionsRequest, type requestConnection } from "./request";

const auth = {
  provider: "calendar",
  auth_url: "https://auth.example.test/sign-in?state=example-state",
  completion_origin: "https://gateway.example.test",
  flow_id: "example-flow",
  completion_secret: "example-private-proof",
};
const sameOriginAuth = {
  ...auth,
  completion_origin: window.location.origin,
  flow_id: "example_flow_123",
};
const returned = { flow_id: sameOriginAuth.flow_id, receipt: "r".repeat(43) };
const response = {
  connected: ["calendar"],
  skipped: [],
  missing_capabilities: [],
};
const code = () => screen.getByLabelText("Return code");
const start = () => fireEvent.click(screen.getByText("Connect service"));
const submit = (receipt = "example-receipt") => {
  fireEvent.change(code(), { target: { value: receipt } });
  fireEvent.click(screen.getByRole("button", { name: "Submit code" }));
};

function setup({
  authorize = vi.fn(async (): Promise<OAuthAuthorization> => auth),
  provider = "calendar" as string | null,
  systemBrowser = true,
} = {}) {
  const caller = new AbortController();
  const accepted = vi.fn();
  const rejected = vi.fn();
  const complete = vi.fn().mockResolvedValue(response);
  const external = vi.fn((event: MouseEvent<HTMLAnchorElement>) => {
    if (systemBrowser) event.preventDefault();
  });
  function Host({ request }: { request: typeof requestConnection }) {
    const heading = useRef<HTMLHeadingElement>(null);
    const { connect, dialog } = useConnectionsConsent(
      request,
      external,
      heading,
    );
    return (
      <>
        <h1 ref={heading} tabIndex={-1}>
          Connections
        </h1>
        <button
          onClick={() => {
            void connect(provider, authorize, caller.signal, undefined, {
              agentName: "Research assistant",
              serviceName: "Calendar",
              audience:
                "This is your personal connection across agents that use it.",
            }).then(accepted, rejected);
          }}
        >
          Connect service
        </button>
        {dialog}
      </>
    );
  }
  const rendered = render(<Host request={complete} />);
  return {
    ...rendered,
    switchRequest: (request: typeof requestConnection) =>
      rendered.rerender(<Host request={request} />),
    caller,
    accepted,
    rejected,
    complete,
    external,
    authorize,
  };
}

class ReturnChannel extends EventTarget {
  static opened: ReturnChannel[] = [];
  closed = false;
  constructor(readonly name: string) {
    super();
    ReturnChannel.opened.push(this);
  }
  close() {
    this.closed = true;
  }
  receive(data: unknown, origin = window.location.origin) {
    if (!this.closed)
      this.dispatchEvent(new MessageEvent("message", { data, origin }));
  }
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  ReturnChannel.opened = [];
});

it.each(["different origin", "missing channel", "external browser"])(
  "keeps manual entry with %s",
  async (fallback) => {
    const user = userEvent.setup();
    const authorization =
      fallback === "different origin" ? auth : sameOriginAuth;
    vi.stubGlobal(
      "BroadcastChannel",
      fallback === "missing channel" ? undefined : ReturnChannel,
    );
    const { complete, external, accepted } = setup({
      authorize: vi.fn(async () => authorization),
      systemBrowser: fallback === "external browser",
    });
    start();
    const link = await screen.findByRole("link", {
      name: "Continue in browser",
    });
    expect(link).toHaveAttribute("href", auth.auth_url);
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    expect(document.body.innerHTML).not.toContain(auth.completion_secret);
    expect(external).not.toHaveBeenCalled();
    expect(complete).not.toHaveBeenCalled();
    await user.click(link);
    expect(external).toHaveBeenCalledWith(expect.anything(), auth.auth_url);
    expect(ReturnChannel.opened).toHaveLength(0);
    expect(
      screen.getByText(/copy the return code from the browser/i),
    ).toBeVisible();
    expect(
      screen.getByText(/never paste it into a conversation/i),
    ).toBeVisible();
    await user.click(code());
    await user.paste(" example-receipt ");
    await user.keyboard("{Enter}");
    expect(complete).toHaveBeenCalledExactlyOnceWith(
      "/api/connections/oauth/complete",
      expect.any(AbortSignal),
      "POST",
      {
        provider: "calendar",
        flow_id: authorization.flow_id,
        completion_secret: auth.completion_secret,
        receipt: "example-receipt",
      },
      expect.anything(),
    );
    expect(accepted).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  },
);

async function launchSignIn() {
  vi.stubGlobal("BroadcastChannel", ReturnChannel);
  const state = setup({
    authorize: vi.fn(async () => sameOriginAuth),
    systemBrowser: false,
  });
  start();
  const link = await screen.findByRole("link", { name: "Continue in browser" });
  expect(ReturnChannel.opened).toHaveLength(0);
  fireEvent.click(link);
  return state;
}

it("hides on Escape and resumes the same sign-in without abandoning the code or starting another", async () => {
  const user = userEvent.setup();
  const { authorize, rejected, accepted } = await launchSignIn();
  expect(screen.getByRole("dialog")).toHaveTextContent("Research assistant");
  expect(screen.getByRole("dialog")).toHaveTextContent("Calendar");
  fireEvent.change(code(), { target: { value: "example-receipt" } });
  await user.keyboard("{Escape}");
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Connect service" }));
  expect(authorize).toHaveBeenCalledTimes(1);
  expect(rejected).toHaveBeenCalledExactlyOnceWith(
    expect.objectContaining({
      message: expect.stringContaining("already in progress"),
    }),
  );
  await user.click(screen.getByRole("button", { name: "Resume sign-in" }));
  expect(code()).toHaveValue("example-receipt");
  expect(screen.getByRole("dialog")).toHaveTextContent(
    "This is your personal connection across agents that use it.",
  );
  submit();
  await waitFor(() => expect(accepted).toHaveBeenCalledTimes(1));
});

async function checkHiddenReceipt(focusedLabel: string) {
  const { accepted, complete } = await launchSignIn();
  let finish!: (value: typeof response) => void;
  complete.mockReturnValueOnce(
    new Promise<typeof response>((resolve) => {
      finish = resolve;
    }),
  );
  fireEvent.click(screen.getByRole("button", { name: "Hide for now" }));
  const resume = screen.getByRole("button", { name: "Resume sign-in" });
  await waitFor(() => expect(resume).toHaveFocus());
  const focused = screen.getByRole("button", { name: focusedLabel });
  const heading = screen.getByRole("heading", { name: "Connections" });
  focused.focus();
  expect(focused).toHaveFocus();
  const [channel] = ReturnChannel.opened;
  expect(channel.name).toBe(
    `mindroom-connections-oauth:${sameOriginAuth.flow_id}`,
  );
  act(() => {
    channel.receive({ ...returned, flow_id: "another-flow" });
    channel.receive(returned, auth.completion_origin);
  });
  expect(complete).not.toHaveBeenCalled();
  act(() => {
    channel.receive(returned);
    channel.receive(returned);
  });
  expect(complete).toHaveBeenCalledExactlyOnceWith(
    "/api/connections/oauth/complete",
    expect.any(AbortSignal),
    "POST",
    {
      ...returned,
      provider: auth.provider,
      completion_secret: auth.completion_secret,
    },
    expect.anything(),
  );
  expect(
    screen.queryByRole("button", { name: "Cancel sign-in" }),
  ).not.toBeInTheDocument();
  expect(
    document.activeElement ===
      (focusedLabel === "Cancel sign-in" ? heading : focused),
    "focus after automatic receipt submit",
  ).toBe(true);
  expect(accepted).not.toHaveBeenCalled();
  await act(async () => finish(response));
  expect(accepted).toHaveBeenCalledTimes(1);
  expect(resume).not.toBeInTheDocument();
  expect(
    document.activeElement ===
      (focusedLabel === "Connect service" ? focused : heading),
    "focus after automatic receipt success",
  ).toBe(true);
}

it.each(["Resume sign-in", "Cancel sign-in", "Connect service"])(
  "checks a same-flow receipt once while hidden with focus on %s",
  checkHiddenReceipt,
);

it.each(["Cancel sign-in", "request switch", "initiator leaves"])(
  "stops listening for a receipt on %s",
  async (change) => {
    const { complete, caller, rejected, switchRequest } = await launchSignIn();
    fireEvent.click(screen.getByRole("button", { name: "Hide for now" }));
    const [channel] = ReturnChannel.opened;
    if (change === "request switch") switchRequest(vi.fn());
    else if (change === "initiator leaves") act(() => caller.abort());
    else fireEvent.click(screen.getByRole("button", { name: change }));
    expect(channel.closed).toBe(true);
    act(() => channel.receive(returned));
    expect(complete).not.toHaveBeenCalled();
    await waitFor(() => expect(rejected).toHaveBeenCalledTimes(1));
    expect(
      screen.queryByRole("button", { name: "Resume sign-in" }),
    ).not.toBeInTheDocument();
  },
);

it("allows the server to pick a group lead and keeps partial details after notifying the caller", async () => {
  const { complete, accepted, caller } = setup({ provider: null });
  complete.mockResolvedValue({
    ...response,
    skipped: [{ provider: "files", reason: "This account is not allowed." }],
    missing_capabilities: ["Event editing"],
  });
  start();
  await screen.findByRole("link", { name: "Continue in browser" });
  submit();
  await screen.findByText("This account is not allowed.", { exact: false });
  expect(accepted).toHaveBeenCalledTimes(1);
  // Refresh can remove the original row and abort its signal.
  act(() => caller.abort());
  expect(screen.getByText("Event editing", { exact: false })).toBeVisible();
  expect(screen.getByText("calendar", { exact: false })).toBeVisible();
  expect(screen.queryByLabelText("Return code")).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Done" }));
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
});

it.each([
  { provider: "files" },
  { auth_url: "https://name:password@auth.example.test" },
  { auth_url: "http://127.0.0.1.example.test/authorize" },
  { auth_url: "http://login.localhost/authorize" },
  { completion_origin: "https://gateway.example.test/return" },
  {
    auth_url: `https://auth.example.test/start?proof=${auth.completion_secret}`,
  },
  { completion_secret: undefined },
  { flow_id: undefined },
])(
  "does not offer a link for a mismatched or unusable start (%j)",
  async (overrides) => {
    const { complete } = setup({
      authorize: vi.fn(async () => ({ ...auth, ...overrides })),
    });
    start();
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not start",
    );
    expect(screen.queryByRole("link")).not.toBeInTheDocument();
    expect(complete).not.toHaveBeenCalled();
  },
);

it.each(["Cancel", "Close", "Escape", "outside click"])(
  "keeps the submitted code exchange running after %s",
  async (dismiss) => {
    const user = userEvent.setup();
    const { complete, accepted, rejected } = setup();
    let finish!: (value: typeof response) => void;
    complete.mockReturnValueOnce(
      new Promise<typeof response>((resolve) => {
        finish = resolve;
      }),
    );
    start();
    fireEvent.change(await screen.findByLabelText("Return code"), {
      target: { value: "example-receipt" },
    });
    await user.click(screen.getByRole("button", { name: "Submit code" }));
    if (dismiss === "Escape") await user.keyboard("{Escape}");
    else if (dismiss === "outside click") {
      fireEvent.pointerDown(document.body);
      fireEvent.click(document.body);
    } else await user.click(screen.getByRole("button", { name: dismiss }));

    expect(screen.getByRole("status")).toHaveTextContent(
      "Checking return code",
    );
    await act(async () => finish(response));
    expect(accepted).toHaveBeenCalledTimes(1);
    expect(rejected).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  },
);

it("ends a missing-code exchange and requires a fresh start from the row", async () => {
  const { authorize, complete, accepted, rejected } = setup();
  complete.mockImplementationOnce(
    adaptConnectionsRequest(async (_path, _init, read) =>
      read(new Response(null, { status: 404 })),
    ),
  );
  authorize
    .mockResolvedValueOnce(auth)
    .mockResolvedValueOnce({ ...auth, flow_id: "new-flow" });
  start();
  await screen.findByRole("link", { name: "Continue in browser" });
  submit();
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "This return code is invalid, expired, or already used. Check connection status before trying again.",
  );
  expect(
    screen.queryByRole("button", { name: /^(Cancel|Try again)$/ }),
  ).not.toBeInTheDocument();
  expect(accepted).toHaveBeenCalledOnce();
  fireEvent.click(screen.getByRole("button", { name: "Done" }));
  expect(rejected).not.toHaveBeenCalled();
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  expect(authorize).toHaveBeenCalledOnce();

  start();
  await screen.findByRole("link", { name: "Continue in browser" });
  expect(code()).toHaveValue("");
  expect(authorize).toHaveBeenCalledTimes(2);
  expect(complete).toHaveBeenCalledOnce();
});

it("drops a late authorization after Cancel", async () => {
  let returnAuthorization!: (value: OAuthAuthorization) => void;
  const { rejected, complete } = setup({
    authorize: vi.fn(
      () =>
        new Promise((resolve) => {
          returnAuthorization = resolve;
        }),
    ),
  });
  start();
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  await act(async () => returnAuthorization(auth));
  expect(rejected).toHaveBeenCalledWith(
    expect.objectContaining({ message: expect.stringMatching(/cancelled/i) }),
  );
  expect(complete).not.toHaveBeenCalled();
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
});

it.each(["caller", "unmount", "request switch"] as const)(
  "aborts submission and drops its late result on %s",
  async (change) => {
    let finish!: (value: unknown) => void;
    const { complete, caller, accepted, rejected, unmount, switchRequest } =
      setup();
    complete.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );
    start();
    await screen.findByRole("link", { name: "Continue in browser" });
    submit();
    const signal = complete.mock.calls[0][1] as AbortSignal;
    if (change === "caller") act(() => caller.abort());
    if (change === "unmount") unmount();
    if (change === "request switch") switchRequest(vi.fn());
    expect(signal.aborted).toBe(true);
    await act(async () => finish(response));
    expect(accepted).not.toHaveBeenCalled();
    expect(rejected).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  },
);

it("shows an account precondition failure without offering an unchecked browser retry", async () => {
  const detail =
    "Account access changed. Reopen Connections and review who can use this account.";
  const send = adaptConnectionsRequest(async (_path, _init, read) =>
    read(new Response(JSON.stringify({ detail }), { status: 412 })),
  );
  const authorize = vi.fn(() =>
    send<OAuthAuthorization>(
      "/api/connections/agents/research/calendar/connect",
      new AbortController().signal,
      "POST",
    ),
  );
  setup({ authorize });
  start();
  expect(await screen.findByText(detail)).toBeVisible();
  expect(
    screen.queryByRole("button", { name: "Try again" }),
  ).not.toBeInTheDocument();
  expect(
    screen.queryByRole("link", { name: "Continue in browser" }),
  ).not.toBeInTheDocument();
  expect(authorize).toHaveBeenCalledOnce();
});
