import { cleanup, render } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { ConnectionIcon } from "./ConnectionIcon.embed";

afterEach(cleanup);

it.each([
  ["LucideAlarmCheckIcon", ["Google Calendar MCP"], "alarm-clock-check"],
  ["SiGooglecalendar", [], "calendar-days"],
  ["Unknown", ["Google Calendar MCP"], "calendar-days"],
  ["constructor", [], "plug"],
])(
  "selects a fixed glyph for %s with no generated icon registry",
  (iconName, names, glyph) => {
    const { container } = render(
      <ConnectionIcon iconName={iconName} names={names} />,
    );
    expect(container.querySelector(`.lucide-${glyph}`)).toBeInTheDocument();
  },
);
