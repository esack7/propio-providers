import type { LLMProvider } from "../interface.js";
import type { ChatRequest } from "../types.js";
import { emitProviderUsage, withProviderTracing } from "../trace.js";
// The opt-in CLI exports its credential-free runner without loading dist or credentials.
// @ts-expect-error JavaScript CLI has no declaration file.
import { runCacheProbe } from "../../scripts/cache-probe.mjs";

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
