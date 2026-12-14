import { act, cleanup, render, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { getIconForTool } from "@/components/Integrations/iconMapping";
import { ConnectionIcon } from "./ConnectionIcon";

afterEach(cleanup);

describe("configured icons", () => {
  it.each([
    ["Book", "book"],
    ["AlarmClockCheck", "alarm-clock-check"],
    ["alarm-clock-check", "alarm-clock-check"],
    ["AlarmCheck", "alarm-clock-check"],
    ["LucideAlarmCheck", "alarm-clock-check"],
    ["AlarmCheckIcon", "alarm-clock-check"],
    ["LucideAlarmCheckIcon", "alarm-clock-check"],
  ])(
    "uses the explicit Lucide icon %s outside the generated registry",
    async (iconName, className) => {
      const { container } = render(
        <ConnectionIcon names={["Google Calendar"]} iconName={iconName} />,
      );
      await waitFor(() =>
        expect(
          container.querySelector(`.lucide-${className}`),
        ).toBeInTheDocument(),
      );
    },
  );

  it.each([
    "__proto__",
    "constructor",
    "toString",
    "icons",
    "createLucideIcon",
    "default",
    "Icon",
    "LucideProvider",
  ])(
    "safely falls back for the non-icon name %s on both pages",
    async (iconName) => {
      let connection!: ReturnType<typeof render>;
      let dashboard!: ReturnType<typeof render>;
      await act(async () => {
        connection = render(<ConnectionIcon names={[]} iconName={iconName} />);
        dashboard = render(<>{getIconForTool(iconName)}</>);
      });
      expect(
        connection.container.querySelector(".lucide-plug"),
      ).toBeInTheDocument();
      expect(
        dashboard.container.querySelector(".lucide-globe"),
      ).toBeInTheDocument();
    },
  );
});
