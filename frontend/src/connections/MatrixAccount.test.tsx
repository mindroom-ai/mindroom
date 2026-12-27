import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { MatrixAccount, type MatrixAccountStatus } from "./MatrixAccount";
import { setSignedInUser } from "./request";

const path = "/api/connections/matrix-account";
const user = "@avery:example.test";
const disconnected: MatrixAccountStatus = {
  available: true,
  reason: null,
  state: "disconnected",
  user_id: null,
  challenge: null,
  error: null,
};

afterEach(() => {
  cleanup();
  setSignedInUser(null);
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it("does not offer an entry for a 404", async () => {
  const fetch = vi.fn().mockResolvedValue(new Response(null, { status: 404 }));
  vi.stubGlobal("fetch", fetch);
  await act(async () => {
    render(<MatrixAccount />);
  });
  expect(fetch).toHaveBeenCalledWith(path, expect.anything());
  expect(screen.queryByRole("group")).toBeNull();
});

it.each(["poll", "cancel"])(
  "uses the right mutation paths after sign-in (%s)",
  async (finish) => {
    vi.useFakeTimers();
    setSignedInUser(user);
    const pending: MatrixAccountStatus = {
      ...disconnected,
      state: "pending",
      challenge: {
        user_code: "BCDFG-HJKLM",
        verification_uri: "https://matrix.example.test/verify",
        verification_uri_complete: null,
        expires_at: "2028-04-03T12:40:00Z",
      },
    };
    const fetch = vi.fn().mockResolvedValueOnce(Response.json(disconnected));
    for (let i = 0; i < 3; i++)
      fetch.mockResolvedValueOnce(Response.json(pending));
    fetch
      .mockResolvedValueOnce(
        Response.json({ ...disconnected, state: "connected", user_id: user }),
      )
      .mockResolvedValueOnce(
        Response.json({
          ...disconnected,
          error: "Disconnected locally, but revocation failed.",
        }),
      );
    vi.stubGlobal("fetch", fetch);
    await act(async () => {
      render(<MatrixAccount />);
    });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Connect" }));
    });
    expect(screen.getByText("BCDFG-HJKLM")).toBeTruthy();
    expect(document.querySelector("time")?.dateTime).toBe(
      "2028-04-03T12:40:00.000Z",
    );
    expect(fetch.mock.calls[1][1]).toMatchObject({
      method: "POST",
      body: "{}",
    });
    for (let i = 0; i < 2; i++) {
      await act(() => vi.advanceTimersByTimeAsync(2500));
      expect(screen.getByText("BCDFG-HJKLM")).toBeVisible();
    }
    if (finish === "cancel") {
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
      });
      expect(fetch.mock.calls[4]).toEqual([
        `${path}/pending`,
        expect.objectContaining({ method: "DELETE" }),
      ]);
    } else {
      await act(() => vi.advanceTimersByTimeAsync(2500));
    }
    expect(screen.getByText(user)).toBeTruthy();
    expect(
      screen.getByRole("heading", { name: "Matrix account" }),
    ).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Disconnect" }));
    const confirm = screen.getByRole("dialog");
    await act(async () => {
      fireEvent.click(
        within(confirm).getByRole("button", { name: "Disconnect" }),
      );
    });
    expect(fetch.mock.calls[5]).toEqual([
      path,
      expect.objectContaining({ method: "DELETE" }),
    ]);
    expect(
      screen.getByText("Disconnected locally, but revocation failed."),
    ).toBeTruthy();
  },
);
