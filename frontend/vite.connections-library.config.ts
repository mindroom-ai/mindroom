import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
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

export default defineConfig({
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
    // Do not load the dashboard's Tailwind PostCSS configuration.
    postcss: {},
    modules: { generateScopedName: "mrConnections_[name]_[local]" },
  },
  build: {
    outDir: "connections-package/dist",
    emptyOutDir: true,
    minify: false,
    lib: {
      entry: fileURLToPath(
        new URL("./src/connections/library.ts", import.meta.url),
      ),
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
