import {
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it } from "vitest";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DialogTrigger,
} from "./dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "./dropdown-menu";
import { PortalContainerContext } from "./portal-scope";

afterEach(cleanup);

function Overlays() {
  return (
    <Dialog>
      <DialogTrigger>Manage account</DialogTrigger>
      <DialogContent>
        <DialogTitle>Account</DialogTitle>
        <DialogDescription>Change account settings.</DialogDescription>
        <DropdownMenu>
          <DropdownMenuTrigger>Actions</DropdownMenuTrigger>
          <DropdownMenuContent>
            <DropdownMenuItem>Disconnect</DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </DialogContent>
    </Dialog>
  );
}

it("keeps the dialog and its menu in the supplied scope and restores focus", async () => {
  const user = userEvent.setup();
  const { container } = render(
    <div data-testid="embed">
      <div data-testid="portals" />
    </div>,
  );
  const portals = screen.getByTestId("portals");
  render(
    <PortalContainerContext.Provider value={portals}>
      <Overlays />
    </PortalContainerContext.Provider>,
    { container: container.appendChild(document.createElement("div")) },
  );

  const opener = screen.getByRole("button", { name: "Manage account" });
  await user.click(opener);
  const dialog = within(portals).getByRole("dialog", { name: "Account" });
  expect(dialog.previousElementSibling).toHaveAttribute("data-state", "open");
  const actions = within(dialog).getByRole("button", { name: "Actions" });
  await user.click(actions);
  expect(
    within(portals).getByRole("menuitem", { name: "Disconnect" }),
  ).toBeVisible();
  await user.keyboard("{Escape}");
  await waitFor(() => expect(actions).toHaveFocus());
  await user.keyboard("{Escape}");
  await waitFor(() => expect(opener).toHaveFocus());
});

it("uses the body portal in the standalone frontend", async () => {
  const user = userEvent.setup();
  const { container } = render(<Overlays />);
  await user.click(screen.getByRole("button", { name: "Manage account" }));
  const dialog = screen.getByRole("dialog", { name: "Account" });
  expect(container).not.toContainElement(dialog);
  expect(dialog.parentElement).toBe(document.body);
});
