import { execFileSync } from "node:child_process";
import {
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const [revision, destination] = process.argv.slice(2);
if (!/^[0-9a-f]{40}$/.test(revision ?? "") || !destination) {
  throw new Error(
    "Usage (from that source revision): bun run pack:connections <full git SHA> <output directory>",
  );
}
const root = fileURLToPath(new URL("..", import.meta.url));
const out = resolve(destination);
const stage = mkdtempSync(join(tmpdir(), "mindroom-connections-"));
const run = (command, ...args) =>
  execFileSync(command, args, { cwd: root, stdio: "inherit" });

try {
  run(
    "bun",
    "run",
    "vite",
    "build",
    "--config",
    "vite.connections-library.config.ts",
    "--outDir",
    join(stage, "dist"),
  );
  run(
    "bun",
    "run",
    "tsc",
    "-p",
    "tsconfig.connections-library.json",
    "--outDir",
    join(stage, "dist/types"),
  );
  const manifest = JSON.parse(
    readFileSync(join(root, "connections-package/package.json"), "utf8"),
  );
  manifest.version = `0.0.0-g${revision}`;
  writeFileSync(
    join(stage, "package.json"),
    `${JSON.stringify(manifest, null, 2)}\n`,
  );
  copyFileSync(join(root, "../LICENSE"), join(stage, "LICENSE"));
  copyFileSync(
    join(root, "node_modules/tailwindcss/LICENSE"),
    join(stage, "LICENSE-Tailwind"),
  );
  writeFileSync(
    join(stage, "NOTICE"),
    `MindRoom Connections UI\n\nSource: https://github.com/mindroom-ai/mindroom/tree/${revision}/frontend/src/connections\n\nThis package includes compiled Tailwind CSS (MIT). See LICENSE-Tailwind.\n`,
  );
  mkdirSync(out, { recursive: true });
  run("npm", "pack", stage, "--pack-destination", out, "--ignore-scripts");
} finally {
  rmSync(stage, { recursive: true, force: true });
}
