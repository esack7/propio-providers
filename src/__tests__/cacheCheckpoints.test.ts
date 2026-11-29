const anthropicCreate = jest.fn();
const bedrockSend = jest.fn();
jest.unstable_mockModule("@anthropic-ai/sdk", () => ({
  default: class {
    messages = { create: anthropicCreate };
    static APIError = class extends Error {};
  },
}));
jest.unstable_mockModule("@aws-sdk/client-bedrock-runtime", () => ({
  BedrockRuntimeClient: class {
    send = bedrockSend;
  },
  ConverseStreamCommand: class {
    constructor(public input: unknown) {}
  },
}));
const { createProvider } = await import("../factory.js");
import type { ChatRequest } from "../types.js";

async function* events(values: unknown[]) {
  yield* values;
}
const models = {
  anthropic: "claude-sonnet-4-6",
  bedrock: "us.anthropic.claude-sonnet-4-6",
} as const;
function provider(type: keyof typeof models) {
  return createProvider({
    name: type,
    type,
    apiKey: "fixture",
    region: "us-east-1",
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
  bedrockSend.mockImplementation(async () => ({ stream: events([]) }));
});

test.each(["anthropic", "bedrock"] as const)(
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
    const bodies =
      type === "anthropic"
        ? anthropicCreate.mock.calls.map((call) => call[0])
        : bedrockSend.mock.calls.map((call) => call[0].input);
    const boundary =
      type === "anthropic"
        ? [
            {
              type: "text",
              text: "Stable instructions",
              cache_control: { type: "ephemeral" },
            },
          ]
        : [
            { text: "Stable instructions" },
            { cachePoint: { type: "default" } },
          ];
    expect(bodies[0].system.slice(0, boundary.length)).toEqual(boundary);
    expect(bodies[1].system.slice(0, boundary.length)).toEqual(boundary);
    expect(JSON.stringify(bodies[0].system)).toContain("Runtime A");
    expect(JSON.stringify(bodies[1].system)).toContain("Runtime B");
    await drain(type, { cacheCheckpoint: undefined });
    const last =
      type === "anthropic"
        ? anthropicCreate.mock.calls[2][0]
        : bedrockSend.mock.calls[2][0].input;
    expect(JSON.stringify(last)).not.toMatch(/cache_control|cachePoint/);
  },
);

test.each(["anthropic", "bedrock"] as const)(
  "%s rejects unsupported models and invalid boundaries before I/O",
  async (type) => {
    await expect(drain(type, { model: "unknown-model" })).rejects.toThrow(
      "checkpoint support",
    );
    await expect(
      drain(type, { cacheCheckpoint: { systemMessageIndex: 9 } }),
    ).rejects.toThrow("systemMessageIndex");
    expect(anthropicCreate).not.toHaveBeenCalled();
    expect(bedrockSend).not.toHaveBeenCalled();
    expect(provider(type).getCapabilities().features).toMatchObject({
      model: models[type],
      transport: type === "anthropic" ? "messages" : "converse_stream",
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

test("Nova accepts default TTL and rejects extended retention", async () => {
  await drain("bedrock", { model: "amazon.nova-lite-v1:0" });
  expect(bedrockSend.mock.calls[0][0].input.system[1]).toEqual({
    cachePoint: { type: "default" },
  });
  await expect(
    drain("bedrock", {
      model: "amazon.nova-lite-v1:0",
      cacheCheckpoint: { systemMessageIndex: 0, ttl: "1h" },
    }),
  ).rejects.toThrow("Nova");
  expect(bedrockSend).toHaveBeenCalledTimes(1);
});

test.each(["anthropic", "bedrock"] as const)(
  "%s sends explicit one-hour TTL",
  async (type) => {
    await drain(type, {
      cacheCheckpoint: { systemMessageIndex: 0, ttl: "1h" },
    });
    const body =
      type === "anthropic"
        ? anthropicCreate.mock.calls[0][0]
        : bedrockSend.mock.calls[0][0].input;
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
    bedrockSend.mockImplementation(async () => ({
      stream: events([
        {
          metadata: {
            usage: {
              inputTokens: 10,
              outputTokens: 0,
              cacheReadInputTokens: count,
              cacheWriteInputTokens: count,
            },
          },
        },
      ]),
    }));
    for (const type of ["anthropic", "bedrock"] as const) {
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

test.each(["anthropic", "bedrock"] as const)(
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
    const body =
      type === "anthropic"
        ? anthropicCreate.mock.calls[0][0]
        : bedrockSend.mock.calls[0][0].input;
    expect(body.system).toEqual(
      type === "anthropic"
        ? [
            {
              type: "text",
              text: "Stable",
              cache_control: { type: "ephemeral" },
            },
            { type: "text", text: "Runtime" },
          ]
        : [
            { text: "Stable" },
            { cachePoint: { type: "default" } },
            { text: "Runtime" },
          ],
    );
  },
);

test("Bedrock retains every nonempty system instruction without a checkpoint", async () => {
  await drain("bedrock", { cacheCheckpoint: undefined });
  expect(bedrockSend.mock.calls[0][0].input.system).toEqual([
    { text: "Stable instructions" },
    { text: "Runtime A" },
  ]);
});
