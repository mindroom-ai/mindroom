import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { MouseEvent } from "react";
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
} = {}) {
  const caller = new AbortController();
  const accepted = vi.fn();
  const rejected = vi.fn();
  const complete = vi.fn().mockResolvedValue(response);
  const external = vi.fn((event: MouseEvent<HTMLAnchorElement>) => {
    event.preventDefault();
  });
  function Host({ request }: { request: typeof requestConnection }) {
    const { connect, dialog } = useConnectionsConsent(request, external);
    return (
      <>
        <button
          onClick={() => {
            void connect(provider, authorize, caller.signal).then(
              accepted,
              rejected,
            );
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

afterEach(cleanup);

it("passes a deliberate click to the host and completes only with the pasted code", async () => {
  const user = userEvent.setup();
  const { complete, external, accepted } = setup();
  start();
  const link = await screen.findByRole("link", { name: "Continue in browser" });
  expect(link).toHaveAttribute("href", auth.auth_url);
  expect(link).toHaveAttribute("rel", "noopener noreferrer");
  expect(document.body.innerHTML).not.toContain(auth.completion_secret);
  expect(external).not.toHaveBeenCalled();
  expect(complete).not.toHaveBeenCalled();
  await user.click(link);
  expect(external).toHaveBeenCalledWith(expect.anything(), auth.auth_url);
  expect(screen.getByText(/never paste it into a conversation/i)).toBeVisible();
  await user.click(code());
  await user.paste(" example-receipt ");
  await user.keyboard("{Enter}");
  expect(complete).toHaveBeenCalledExactlyOnceWith(
    "/api/connections/oauth/complete",
    expect.any(AbortSignal),
    "POST",
    {
      provider: "calendar",
      flow_id: auth.flow_id,
      completion_secret: auth.completion_secret,
      receipt: "example-receipt",
    },
    expect.anything(),
  );
  expect(accepted).toHaveBeenCalledTimes(1);
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
});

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

it("asks to check connection status after a missing return code", async () => {
  const { authorize, complete, accepted } = setup();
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
  expect(accepted).not.toHaveBeenCalled();
  expect(complete).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  await screen.findByRole("link", { name: "Continue in browser" });
  expect(code()).toHaveValue("");
  submit("new-receipt");
  await waitFor(() => expect(accepted).toHaveBeenCalledTimes(1));
  expect(complete).toHaveBeenLastCalledWith(
    expect.any(String),
    expect.any(AbortSignal),
    "POST",
    expect.objectContaining({ flow_id: "new-flow", receipt: "new-receipt" }),
    expect.anything(),
  );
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
