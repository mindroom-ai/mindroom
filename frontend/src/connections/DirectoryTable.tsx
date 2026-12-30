import type { ReactNode } from "react";

// Keep table semantics when the same rows reflow in a narrow pane.
export function DirectoryTable({
  label,
  headings,
  primary = false,
  children,
}: {
  label: string;
  headings: string[];
  primary?: boolean;
  children: ReactNode;
}) {
  return (
    <table
      role="table"
      aria-label={label}
      className={
        primary ? "directory-table directory-primary" : "directory-table"
      }
    >
      <thead role="rowgroup">
        <tr role="row">
          {headings.map((heading) => (
            <th key={heading} role="columnheader" scope="col">
              {heading}
            </th>
          ))}
        </tr>
      </thead>
      <tbody role="rowgroup">{children}</tbody>
    </table>
  );
}

export function DirectoryCell({
  label,
  id,
  children,
}: {
  label?: string;
  id?: string;
  children: ReactNode;
}) {
  return (
    <td role="cell" className="directory-cell">
      {label && (
        <span className="directory-mobile-label" aria-hidden="true">
          {label}
        </span>
      )}
      <div id={id}>{children}</div>
    </td>
  );
}

export function DirectoryInset({
  columns,
  children,
}: {
  columns: number;
  children: ReactNode;
}) {
  return (
    <tr role="row" className="directory-inset">
      <td role="cell" colSpan={columns}>
        {children}
      </td>
    </tr>
  );
}

export const gatewayHeading = "MCP gateway";
export const accountHeading = "Connection";
export const agentToolsHeading = "Tools & connections";
export const toolHeadings = (identity: "Agent" | "Tool", gateway: boolean) => [
  identity,
  accountHeading,
  ...(gateway ? [gatewayHeading] : []),
  "Actions",
];
