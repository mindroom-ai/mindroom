import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/postcss";
import type { Plugin } from "postcss";
import { defineConfig } from "vite";

const manifest: {
  peerDependencies: Record<string, string>;
  dependencies?: Record<string, string>;
} = JSON.parse(
  readFileSync(
    new URL("./connections-package/package.json", import.meta.url),
    "utf8",
  ),
);
const external = Object.keys({
  ...manifest.peerDependencies,
  ...manifest.dependencies,
});

const file = (relative: string) =>
  fileURLToPath(new URL(relative, import.meta.url));

// Scope every compiled selector, including Tailwind's fallback property resets.
// CSS custom-property registrations and keyframes are global even with scoped selectors.
const scopeCSS: Plugin = {
  postcssPlugin: "mindroom-connections-scope",
  OnceExit(root, { result }) {
    if (!result.opts.from?.endsWith("/connections-embed.css")) return;
    const scope = ".mr-connections-root";
    const properties = new Set<string>();
    const animations = new Set<string>();
    root.walkAtRules("property", (rule) => {
      properties.add(rule.params);
    });
    root.walkAtRules("keyframes", (rule) => {
      animations.add(rule.params);
    });
    root.walkDecls(/^--/, (decl) => {
      properties.add(decl.prop);
    });
    const property = (name: string) =>
      properties.has(name) ? `--mr-connections-${name.slice(2)}` : name;
    root.walkAtRules("property", (rule) => {
      rule.params = property(rule.params);
    });
    root.walkAtRules("keyframes", (rule) => {
      rule.params = `mr-connections-${rule.params}`;
    });
    root.walkDecls((decl) => {
      decl.prop = property(decl.prop);
      decl.value = decl.value.replace(/--[\w-]+/g, property);
      if (
        decl.prop.startsWith("--") ||
        decl.prop === "animation" ||
        decl.prop === "animation-name"
      ) {
        decl.value = decl.value.replace(/[\w-]+/g, (word) =>
          animations.has(word) ? `mr-connections-${word}` : word,
        );
      }
    });
    root.walkRules((rule) => {
      for (
        let parent = rule.parent;
        parent && parent.type !== "root";
        parent = parent.parent
      ) {
        if (
          parent.type === "rule" ||
          (parent.type === "atrule" && parent.name === "keyframes")
        )
          return;
      }
      rule.selectors = [
        ...new Set(
          rule.selectors.map((selector) => {
            if (
              selector === ":root" ||
              selector === ":host" ||
              selector === "html"
            )
              return scope;
            return selector.startsWith(scope)
              ? selector
              : `${scope} ${selector}`;
          }),
        ),
      ];
    });
  },
};

export default defineConfig({
  resolve: {
    alias: [
      { find: "@", replacement: file("./src") },
      {
        find: /^\.\/ConnectionIcon(?:\.js)?$/,
        replacement: file("./src/connections/ConnectionIcon.embed.tsx"),
      },
      {
        find: /^react-icons\/fa$/,
        replacement: file("./connections-package/consent-icons.ts"),
      },
    ],
  },
  publicDir: false,
  plugins: [
    react(),
    {
      name: "connections-external-dependencies",
      generateBundle(_options, bundle) {
        for (const output of Object.values(bundle)) {
          if (output.type !== "chunk") continue;
          const bundled = output.moduleIds.find((id) =>
            id.includes("/node_modules/"),
          );
          if (bundled)
            this.error(
              `Declare the runtime dependency in connections-package/package.json: ${bundled}`,
            );
        }
      },
    },
  ],
  css: {
    postcss: { plugins: [tailwind({ optimize: false }), scopeCSS] },
    modules: { generateScopedName: "mrConnections_[name]_[local]" },
  },
  build: {
    outDir: "connections-package/dist",
    emptyOutDir: true,
    minify: true,
    lib: {
      entry: file("./connections-package/entry.ts"),
      formats: ["es"],
      fileName: "connections",
      cssFileName: "connections",
    },
    rolldownOptions: {
      external: (id) =>
        external.some((pkg) => id === pkg || id.startsWith(`${pkg}/`)),
    },
  },
});
