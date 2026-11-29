import type { LLMProvider } from "../interface.js";
import { execFileSync } from "node:child_process";
import {
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import type { ChatRequest } from "../types.js";
import { emitProviderUsage, withProviderTracing } from "../trace.js";
// The opt-in CLI exports its credential-free runner without loading dist or credentials.
// @ts-expect-error JavaScript CLI has no declaration file.
import { runCacheProbe } from "../../scripts/cache-probe.mjs";

test("probe imports without build output and CLI loads its module-relative artifact", () => {
  const root = mkdtempSync(join(tmpdir(), "cache-probe-"));
  try {
    mkdirSync(join(root, "scripts"));
    const script = join(root, "scripts/cache-probe.mjs");
    copyFileSync(
      new URL("../../scripts/cache-probe.mjs", import.meta.url),
      script,
    );
    const output = execFileSync(process.execPath, [
      "--input-type=module",
      "-e",
      `const probe = await import(${JSON.stringify(pathToFileURL(script).href)}); console.log(typeof probe.runCacheProbe);`,
    ]);
    expect(output.toString().trim()).toBe("function");

    mkdirSync(join(root, "dist"));
    writeFileSync(join(root, "package.json"), '{"type":"module"}');
    writeFileSync(
      join(root, "dist/index.js"),
      'console.log("loaded probe artifact"); process.exit(0);',
    );
    expect(
      execFileSync(process.execPath, [script], { cwd: tmpdir() })
        .toString()
        .trim(),
    ).toBe("loaded probe artifact");
    const linkedScript = join(root, "linked-probe.mjs");
    symlinkSync(script, linkedScript);
    expect(
      execFileSync(process.execPath, [linkedScript], { cwd: tmpdir() })
        .toString()
        .trim(),
    ).toBe("loaded probe artifact");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test.each([undefined, 0, 128])(
  "probe prints observed usage or explicit unavailability (%s)",
  async (cacheReadInputTokens) => {
    const requests: ChatRequest[] = [];
    const provider: LLMProvider = {
      name: "fixture",
      getCapabilities: () => ({ contextWindowTokens: 8192 }),
      async *streamChat(request) {
        requests.push(request);
        if (cacheReadInputTokens !== undefined)
          emitProviderUsage({
            provider: "fixture",
            request,
            availability: "reported",
            reportKind: "cumulative",
            usage: { inputTokens: 256, cacheReadInputTokens },
          });
        yield { type: "assistant_text", delta: "OK" };
      },
    };
    const lines: string[] = [];
    await runCacheProbe({
      provider,
      model: "fixture-model",
      prefixTokens: 16,
      withProviderTracing,
      write: (line: string) => lines.push(line),
    });
    expect(lines).toHaveLength(2);
    for (const [index, line] of lines.entries()) {
      const result = JSON.parse(line);
      expect(result.step).toBe(index + 1);
      expect(result.usage).toHaveLength(1);
      expect(result.usage[0].availability).toBe(
        cacheReadInputTokens === undefined ? "unavailable" : "reported",
      );
      expect(result.usage[0].usage?.cacheReadInputTokens).toBe(
        cacheReadInputTokens,
      );
      expect(requests[index]!.trace).toMatchObject({ purpose: "answer" });
      expect(requests[index]!.trace!.requestId).toMatch(/^[0-9a-f-]{36}$/);
    }
    expect(requests[0]!.trace!.requestId).not.toBe(
      requests[1]!.trace!.requestId,
    );
    expect(requests[0]!.trace!.sessionId).toBe(requests[1]!.trace!.sessionId);
    expect(requests[0]!.messages).toEqual(requests[1]!.messages);
  },
);
