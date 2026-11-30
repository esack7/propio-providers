const anthropicCreate = jest.fn();
jest.unstable_mockModule("@anthropic-ai/sdk", () => ({
  default: class {
    messages = { create: anthropicCreate };
    static APIError = class extends Error {};
  },
}));
const { createProvider } = await import("../factory.js");
import type { ChatRequest } from "../types.js";

async function* events(values: unknown[]) {
  yield* values;
}
const models = {
  anthropic: "claude-sonnet-4-6",
} as const;
function provider(type: keyof typeof models) {
  return createProvider({
    name: type,
    type,
    apiKey: "fixture",
    defaultModel: models[type],
    models: [
      { name: "Selected", key: models[type], contextWindowTokens: 200000 },
    ],
  });
}
async function drain(
  type: keyof typeof models,
  overrides: Partial<ChatRequest> = {},
) {
  const records: unknown[] = [];
  for await (const _ of provider(type).streamChat({
    model: models[type],
    messages: [
      { role: "system", content: "Stable instructions" },
      { role: "system", content: "Runtime A" },
      { role: "user", content: "Hi" },
    ],
    cacheCheckpoint: { systemMessageIndex: 0 },
    onTraceEvent: (event) => {
      records.push(event);
    },
    trace: {
      sessionId: "s",
      runId: "r",
      turnId: "t",
      requestId: "q",
      purpose: "answer",
      operationId: "op",
    },
    ...overrides,
  })) {
    /* drain */
  }
  return records;
}
beforeEach(() => {
  jest.clearAllMocks();
  anthropicCreate.mockImplementation(async () => events([]));
});

test.each(["anthropic"] as const)(
  "%s places one stable checkpoint and preserves changing runtime content",
  async (type) => {
    await drain(type);
    await drain(type, {
      messages: [
        { role: "system", content: "Stable instructions" },
        { role: "system", content: "Runtime B" },
        { role: "user", content: "Tool result" },
      ],
    });
    const bodies = anthropicCreate.mock.calls.map((call) => call[0]);
    const boundary = [
      {
        type: "text",
        text: "Stable instructions",
        cache_control: { type: "ephemeral" },
      },
    ];
    expect(bodies[0].system.slice(0, boundary.length)).toEqual(boundary);
    expect(bodies[1].system.slice(0, boundary.length)).toEqual(boundary);
    expect(JSON.stringify(bodies[0].system)).toContain("Runtime A");
    expect(JSON.stringify(bodies[1].system)).toContain("Runtime B");
    await drain(type, { cacheCheckpoint: undefined });
    const last = anthropicCreate.mock.calls[2][0];
    expect(JSON.stringify(last)).not.toMatch(/cache_control|cachePoint/);
  },
);

test.each(["anthropic"] as const)(
  "%s rejects unsupported models and invalid boundaries before I/O",
  async (type) => {
    await expect(drain(type, { model: "unknown-model" })).rejects.toThrow(
      "checkpoint support",
    );
    await expect(
      drain(type, { cacheCheckpoint: { systemMessageIndex: 9 } }),
    ).rejects.toThrow("systemMessageIndex");
    expect(anthropicCreate).not.toHaveBeenCalled();
    expect(provider(type).getCapabilities().features).toMatchObject({
      model: models[type],
      transport: "messages",
      promptCaching: {
        support: "supported",
        controls: ["cacheCheckpoint"],
        readTokens: "supported",
        writeTokens: "supported",
      },
    });
    expect(
      provider(type).getCapabilities("unknown-model").features?.promptCaching
        .controls,
    ).toEqual([]);
  },
);

test.each(["anthropic"] as const)(
  "%s sends explicit one-hour TTL",
  async (type) => {
    await drain(type, {
      cacheCheckpoint: { systemMessageIndex: 0, ttl: "1h" },
    });
    const body = anthropicCreate.mock.calls[0][0];
    expect(JSON.stringify(body.system)).toContain('"ttl":"1h"');
  },
);

test.each([undefined, 0, 1200])(
  "native cache counters preserve %s",
  async (count) => {
    anthropicCreate.mockImplementation(async () =>
      events([
        {
          type: "message_start",
          message: {
            id: "m",
            model: models.anthropic,
            usage: {
              input_tokens: 10,
              output_tokens: 0,
              cache_read_input_tokens: count,
              cache_creation_input_tokens: count,
            },
          },
        },
      ]),
    );
    for (const type of ["anthropic"] as const) {
      const records = await drain(type);
      const usage = records.find(
        (event: any) => event.type === "provider_usage_reported",
      ) as any;
      expect(usage).toBeDefined();
      expect(usage.usage.cacheReadInputTokens).toBe(count);
      expect(usage.usage.cacheWriteInputTokens).toBe(count);
    }
  },
);

test.each(["anthropic"] as const)(
  "%s omits empty blocks without moving the original checkpoint",
  async (type) => {
    await drain(type, {
      messages: [
        { role: "system", content: "" },
        { role: "system", content: "Stable" },
        { role: "system", content: "  " },
        { role: "system", content: "Runtime" },
        { role: "user", content: "Hi" },
      ],
      cacheCheckpoint: { systemMessageIndex: 1 },
    });
    const body = anthropicCreate.mock.calls[0][0];
    expect(body.system).toEqual([
      {
        type: "text",
        text: "Stable",
        cache_control: { type: "ephemeral" },
      },
      { type: "text", text: "Runtime" },
    ]);
  },
);
