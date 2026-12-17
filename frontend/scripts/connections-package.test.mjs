import assert from "node:assert/strict";
import postcss from "postcss";
import { build } from "vite";
import { test } from "vitest";

// Run from frontend: bun run test --run --maxWorkers=1 scripts/connections-package.test.mjs
test("packed CSS includes the workspace rules without styling the host", async () => {
  const buildResult = await build({
    configFile: "vite.connections-library.config.ts",
    build: { write: false },
  });
  const [{ output }] = [buildResult].flat();
  const asset = output.find(({ fileName }) => fileName === "connections.css");
  assert.ok(asset);
  const css = postcss.parse(asset.source.toString());
  for (const rule of [
    ".bg-primary",
    ".animate-spin",
    ".glass-overlay",
    ".directory-mobile-label",
    "[data-theme",
  ]) {
    assert.ok(
      css.toString().includes(rule),
      `missing workspace styling: ${rule}`,
    );
  }
  let stacksByContainer = false;
  css.walkAtRules("container", (rule) => {
    if (/^connections-directory\s*\(width\s*<\s*39rem\)$/.test(rule.params)) {
      stacksByContainer ||= rule.toString().includes(".directory-table");
    }
  });
  assert.ok(stacksByContainer, "directory must stack by available pane width");
  css.walkRules((rule) => {
    for (let parent = rule.parent; parent; parent = parent.parent) {
      if (parent.type === "atrule" && parent.name === "keyframes") return;
      if (parent.type === "rule") return; // A nested Tailwind rule inherits its parent's scope.
    }
    for (const selector of rule.selectors) {
      assert.match(
        selector,
        /^\.(?:mr-connections-root|mrConnections_)/,
        `unscoped: ${selector}`,
      );
    }
  });
  for (const [target, property] of [
    ["*", "padding"],
    ["*", "border-color"],
    ["button", "border-radius"],
    ["select", "border-radius"],
  ]) {
    let found = false;
    css.walkDecls(property, (decl) => {
      const rule = decl.parent;
      if (!rule.selectors?.includes(`.mr-connections-root ${target}`)) return;
      found = true;
      assert.ok(
        rule.parent.name === "layer" && !decl.important,
        `workspace reset overrides host styles: ${target} { ${property} }`,
      );
    });
    assert.ok(found, `missing workspace reset: ${target} { ${property} }`);
  }
  css.walkAtRules(/^(keyframes|property)$/, (rule) => {
    assert.match(
      rule.params,
      /^(--)?mr-connections-/,
      `global name: ${rule.params}`,
    );
  });
  css.walkAtRules(/^(import|font-face)$/, (rule) =>
    assert.fail(`unexpected @${rule.name}`),
  );
});
