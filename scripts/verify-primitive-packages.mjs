import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  mkdtempSync,
  readFileSync,
  writeFileSync,
  copyFileSync,
  rmSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

assert.deepEqual(
  process.argv.slice(2),
  ["provider-contract", "provider"],
  "Unknown slice/criterion; expected provider-contract provider",
);
const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const temporary = mkdtempSync(join(tmpdir(), "providers-contract-"));
const env = {
  ...process.env,
  NODE_PATH: "",
  NODE_OPTIONS: "",
  npm_config_cache: join(temporary, "cache"),
};
function run(command, args, cwd = temporary) {
  return execFileSync(command, args, {
    cwd,
    env,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "inherit"],
  });
}
try {
  const packed = JSON.parse(
    run("npm", ["pack", "--json", "--pack-destination", temporary], root),
  )[0];
  const tarball = join(temporary, packed.filename);
  writeFileSync(
    join(temporary, "package.json"),
    JSON.stringify({ private: true, type: "module" }),
  );
  run("npm", [
    "install",
    "--omit=dev",
    "--ignore-scripts",
    "--no-audit",
    "--no-fund",
    tarball,
  ]);
  const installed = join(temporary, "node_modules/@propio-ai/providers");
  const manifest = JSON.parse(
    readFileSync(join(installed, "package.json"), "utf8"),
  );
  assert.equal(manifest.type, "module");
  assert.equal(manifest.engines.node, ">=20");
  assert.deepEqual(Object.keys(manifest.exports), ["."]);
  for (const entry of [
    manifest.main,
    manifest.types,
    manifest.exports["."].import,
    manifest.exports["."].types,
  ])
    assert.ok(readFileSync(join(installed, entry)).length);
  copyFileSync(
    join(root, "scripts/fixtures/provider-contract/consumer.ts"),
    join(temporary, "consumer.ts"),
  );
  copyFileSync(
    join(root, "scripts/fixtures/provider-contract/replay.ts"),
    join(temporary, "replay.ts"),
  );
  run("npm", [
    "install",
    "--no-save",
    "--ignore-scripts",
    "--no-audit",
    "--no-fund",
    "@types/node@25.5.2",
  ]);
  // The compiler is tooling only; type resolution starts in the isolated consumer.
  run(process.execPath, [
    join(root, "node_modules/typescript/bin/tsc"),
    "consumer.ts",
    "--module",
    "NodeNext",
    "--moduleResolution",
    "NodeNext",
    "--target",
    "ES2022",
    "--strict",
    "--skipLibCheck",
    "false",
    "--types",
    "node",
    "--outDir",
    "output",
  ]);
  process.stdout.write(run(process.execPath, ["output/consumer.js"]));
  console.log(
    JSON.stringify({
      slice: "provider-contract",
      criterion: "provider",
      reviewedCommit: process.env.PRIMITIVE_PACKAGES_COMMIT ?? null,
      node: process.version,
      npm: run("npm", ["--version"]).trim(),
      artifact: {
        name: manifest.name,
        version: manifest.version,
        integrity: packed.integrity,
        sha256: createHash("sha256")
          .update(readFileSync(tarball))
          .digest("hex"),
      },
    }),
  );
} finally {
  rmSync(temporary, { recursive: true, force: true });
}
